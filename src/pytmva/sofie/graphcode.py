"""The C++ around a graph network's parts: what ``infer`` does with a graph's tensors.

Each part - of the edges, the nodes and the whole graph - is a session of its own; the code here
gathers what a part reads, calls it, and writes what it answers back into the graph. It is ROOT's
text, with the sizes put in by name: ``$e_in`` and ``$e`` are how many numbers an edge has before
and after, ``$n_in`` and ``$n`` a node, ``$g_in`` and ``$g`` the graph.
"""

from __future__ import annotations

from string import Template

__all__ = ["EDGES", "GLOBALS", "NETWORK", "NODES", "SUM"]

#: ``RFunction_Sum``: the sum of some rows, number by number.
SUM = """
//--------- GNN_Aggregate_Function---Aggregate_by_Sum
std::vector<float> Aggregate_by_Sum(const int& num_features, const std::vector<float*>& inputs){
\tstd::vector<float> result(num_features,0);
\tfor(auto &it:inputs){
\t\tstd::transform(result.begin(), result.end(), it, result.begin(), std::plus<float>());
\t}
\treturn result;
}"""

#: What a network that passes nothing along the edges does with them, where it has a part for them.
EDGES = Template("""
// --- Edge Update ---
size_t n_edges = input_graph.edge_data.GetShape()[0];
for (size_t k = 0; k < n_edges; k++) {$blank
   std::copy(input_graph.edge_data.GetData() + k * $e_in, input_graph.edge_data.GetData() \
+ (k + 1) * $e_in, fEdgeInputs.begin() + k * $e_in);
}
auto edgeUpdates = edge_update.infer(n_edges,fEdgeInputs.data());
$e_resize
for (size_t k = 0; k < n_edges; k++) {$blank
   std::copy(edgeUpdates.begin()+ k * $e, edgeUpdates.begin()+ (k+1) * $e,\
input_graph.edge_data.GetData() + k * $e);
}

""")

#: The same of the nodes.
NODES = Template("""
// --- Node Update ---
size_t n_nodes = input_graph.node_data.GetShape()[0];
for (size_t k = 0; k < n_nodes; k++) {$blank
   std::copy(input_graph.node_data.GetData() + k * $n_in, input_graph.node_data.GetData() \
+ (k + 1) * $n_in, fNodeInputs.begin() + k * $n_in);
}
auto nodeUpdates = node_update.infer(n_nodes,fNodeInputs.data());
$n_resize
for (size_t k = 0; k < n_nodes; k++) {$blank
   std::copy(nodeUpdates.begin()+ k * $n, nodeUpdates.begin() + (k+1) * $n,\
input_graph.node_data.GetData() + k * $n);
}

""")

#: And of the numbers the whole graph has.
GLOBALS = Template("""
// --- Global Update ---
std::vector<float> Global_Data = global_update.infer(input_graph.global_data.GetData());
$g_resize
std::copy(Global_Data.begin(), Global_Data.end(), input_graph.global_data.GetData());
""")

#: A network that passes along the edges: an edge reads its two nodes and the graph, a node the
#: sum of the edges that end in it, and the graph the sums of all the edges and all the nodes.
NETWORK = Template("""struct Session {

// Instantiating session objects for graph components
Edge_Update::Session edge_update;
Node_Update::Session node_update;
Global_Update::Session global_update;

std::vector<float> fEdgeUpdates = std::vector<float>($edges*$e);


std::vector<float> fNodeUpdates = std::vector<float>($nodes*$n);

// input vectors for edge update
std::vector<float> fEdgeInputs = std::vector<float>($edges*$e_in);
std::vector<float> fRecNodeInputs = std::vector<float>($edges*$n_in);
std::vector<float> fSndNodeInputs = std::vector<float>($edges*$n_in);
std::vector<float> fGlobInputs = std::vector<float>($edges*$g_in);


// input vectors for node update
std::vector<float> fNodeInputs = std::vector<float>($nodes*$n_in);
std::vector<float> fNodeEdgeAggregate = std::vector<float>($nodes*$n_in, 0);
std::vector<float> fNodeAggregateTemp;

void infer(TMVA::Experimental::SOFIE::GNN_Data& input_graph){

// --- Edge Update ---
size_t n_edges = input_graph.edge_data.GetShape()[0];
if (n_edges > $edges)
   throw std::runtime_error("Number of input edges larger than $edges" );

auto receivers = input_graph.edge_index.GetData();
auto senders = input_graph.edge_index.GetData() + n_edges;
for (size_t k = 0; k < n_edges; k++) {$blank
   std::copy(input_graph.edge_data.GetData() + k * $e_in, input_graph.edge_data.GetData() \
+ (k + 1) * $e_in, fEdgeInputs.begin() + k * $e_in);
   std::copy(input_graph.node_data.GetData() + receivers[k] * $n_in, \
input_graph.node_data.GetData() + (receivers[k] + 1) * $n_in, fRecNodeInputs.begin() + k * $n_in);
   std::copy(input_graph.node_data.GetData() + senders[k] * $n_in, \
input_graph.node_data.GetData() + (senders[k] + 1) * $n_in, fSndNodeInputs.begin() + k * $n_in);
   std::copy(input_graph.global_data.GetData(), input_graph.global_data.GetData() + $g_in, \
fGlobInputs.begin() + k * $g_in);
}
fEdgeUpdates = edge_update.infer(n_edges,fEdgeInputs.data(), fRecNodeInputs.data(), \
fSndNodeInputs.data(), fGlobInputs.data());
$e_resize
for (size_t k = 0; k < n_edges; k++) {$blank
   std::copy(fEdgeUpdates.begin()+ k * $e, fEdgeUpdates.begin()+ (k+1) * $e,\
input_graph.edge_data.GetData() + k * $e);
}



// --- Node Update ---
size_t n_nodes = input_graph.node_data.GetShape()[0];
for (size_t k = 0; k < n_nodes; k++) {$blank
   std::copy(input_graph.node_data.GetData() + k * $n_in, input_graph.node_data.GetData() \
+ (k + 1) * $n_in, fNodeInputs.begin() + k * $n_in);
}

std::fill(fNodeEdgeAggregate.begin(), fNodeEdgeAggregate.end(), 0.);

// resize global vector feature to number of nodes if needed
if (n_nodes > n_edges) {
   fGlobInputs.resize( n_nodes * $g_in);
   for (size_t k = n_edges; k < n_nodes; k++)
      std::copy(fGlobInputs.begin(), fGlobInputs.begin() + $g_in , fGlobInputs.begin() \
+ k * $g_in);
}

// aggregate edges going to a node
for (size_t j = 0; j < n_nodes; j++) {
   std::vector<float *> edgesData; edgesData.reserve( int(n_edges/n_nodes) +1);
   for (size_t k = 0; k < n_edges; k++) {
      if (receivers[k] == j)$blank
         edgesData.emplace_back(input_graph.edge_data.GetData() + k * $e);
   }
   fNodeAggregateTemp = Aggregate_by_Sum($e,edgesData);
   std::copy(fNodeAggregateTemp.begin(), fNodeAggregateTemp.end(), fNodeEdgeAggregate.begin() \
+ $e * j);
}

fNodeUpdates = node_update.infer(n_nodes,fNodeEdgeAggregate.data(),fNodeInputs.data(),\
fGlobInputs.data());
$n_resize
for (size_t k = 0; k < n_nodes; k++) {$blank
   std::copy(fNodeUpdates.begin()+ k * $n, fNodeUpdates.begin() + (k+1) * $n,\
input_graph.node_data.GetData() + k * $n);
}

std::vector<float *> allEdgesData; allEdgesData.reserve(n_edges);
for (size_t k = 0; k < n_edges; k++) {
   allEdgesData.emplace_back(input_graph.edge_data.GetData() + k * $e);
}
std::vector<float *> allNodesData; allNodesData.reserve(n_nodes);
for (size_t k = 0; k < n_nodes; k++) {
   allNodesData.emplace_back(input_graph.node_data.GetData() + k * $n);
}

// --- Global Update ---
std::vector<float> Edge_Global_Aggregate = Aggregate_by_Sum($e,allEdgesData);
std::vector<float> Node_Global_Aggregate = Aggregate_by_Sum($n,allNodesData);
std::vector<float> Global_Data = global_update.infer(Edge_Global_Aggregate.data(),\
Node_Global_Aggregate.data(),input_graph.global_data.GetData());$g_resize
std::copy(Global_Data.begin(), Global_Data.end(), input_graph.global_data.GetData());
}
};
""")

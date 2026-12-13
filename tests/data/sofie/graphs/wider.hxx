//Code generated automatically by TMVA for Inference of Model file [wider] at [Sat Dec 12 23:38:38 2026] 

#ifndef ROOT_TMVA_SOFIE_WIDER
#define ROOT_TMVA_SOFIE_WIDER

#include <cmath>
#include <algorithm>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>

namespace TMVA_SOFIE_wider{
namespace BLAS{
	extern "C" void sgemv_(const char * trans, const int * m, const int * n, const float * alpha, const float * A,
	                       const int * lda, const float * X, const int * incx, const float * beta, const float * Y, const int * incy);
	extern "C" void saxpy_(const int * n, const float * alpha, const float * x,
	                         const int * incx, float * y, const int * incy);
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS


namespace Edge_Update{
struct Session {

//--------- GNN_Update_Function---edge_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_edge_blocklinearw0 = std::vector<float>(52);
float * tensor_edge_blocklinearw0 = fTensor_edge_blocklinearw0.data();
std::vector<float> fTensor_edge_blocklinearb0 = std::vector<float>(4);
float * tensor_edge_blocklinearb0 = fTensor_edge_blocklinearb0.data();

// --- Positioning intermediate tensor memory --//--- declare the dynamic tensors
float * tensor_edge_updateGemm1 = nullptr;
float * tensor_edge_updateInputConcat = nullptr;
//--- dynamic tensors pool
std::vector<char> fDynamicMemoryPool;


size_t fNum_edges;


Session(std::string filename ="wider.dat",
        size_t num_edges = 7) {


   fNum_edges = num_edges;

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   f.seekg(0);
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_edge_blocklinearw0, "tensor_edge_blocklinearw0", 52);
   ReadTensorFromStream(f, tensor_edge_blocklinearb0, "tensor_edge_blocklinearb0", 4);
   f.close();

//  dynamic tensor memory management
   std::vector<TMVA::Experimental::SOFIE::TensorLifeInfo> dynamicTensorInfos;
   dynamicTensorInfos.reserve(2);
   dynamicTensorInfos.push_back( {0, 2, 4* (num_edges * 13) }); // tensor_edge_updateInputConcat

   auto memory_result = OrganizeMemory(dynamicTensorInfos);

//  allocating now the memory
   fDynamicMemoryPool = std::vector<char>(memory_result.total_bytes);
   int idx = 0;
   tensor_edge_updateInputConcat = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
}



std::vector<float> infer(size_t num_edges,float const* tensor_edge,float const* tensor_receiver,float const* tensor_sender,float const* tensor_global){
   std::vector<float > output_tensor_edge_updateGemm1(num_edges * 4);
   if (num_edges > fNum_edges) {
      throw std::runtime_error("TMVA-SOFIE: dynamic input tensor shape parameter num_edges exceeds the initialized maximum allowed shape.");
   }
   doInfer(*this, num_edges,tensor_edge,tensor_receiver,tensor_sender,tensor_global, output_tensor_edge_updateGemm1.data() );
   output_tensor_edge_updateGemm1.resize(num_edges * 4);
   return {output_tensor_edge_updateGemm1};
}
inline void doInfer(Session const &session, size_t num_edges,float const* tensor_edge,float const* tensor_receiver,float const* tensor_sender,float const* tensor_global, float *tensor_edge_updateGemm1 ) {


//--------- Concat op_0 --> edge_updateInputConcat  { num_edges , 13 }
   for (size_t i0 = 0; i0 < num_edges; ++i0) {
         int idxOut = 13*i0;
         int idxIn0 = 3*i0;
         for (size_t iC = 0; iC < 3; ++iC) {
            tensor_edge_updateInputConcat[idxOut+iC] = tensor_edge[idxIn0+iC];
         }
         idxOut += 3;
         int idxIn1 = 4*i0;
         for (size_t iC = 0; iC < 4; ++iC) {
            tensor_edge_updateInputConcat[idxOut+iC] = tensor_receiver[idxIn1+iC];
         }
         idxOut += 4;
         int idxIn2 = 4*i0;
         for (size_t iC = 0; iC < 4; ++iC) {
            tensor_edge_updateInputConcat[idxOut+iC] = tensor_sender[idxIn2+iC];
         }
         idxOut += 4;
         int idxIn3 = 2*i0;
         for (size_t iC = 0; iC < 2; ++iC) {
            tensor_edge_updateInputConcat[idxOut+iC] = tensor_global[idxIn3+iC];
         }
   }

//--------- Gemm op_1 { num_edges , 13 } * { 13 , 4 } -> { num_edges , 4 }
   for (size_t j = 0; j < num_edges; j++) { 
      size_t y_index = 4 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_edge_updateGemm1 + y_index, tensor_edge_blocklinearb0, 4);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_edge_updateGemm1, false, false, 4, num_edges, 13, 1, tensor_edge_blocklinearw0, tensor_edge_updateInputConcat, 1,nullptr);

}
};
}


namespace Node_Update{
struct Session {

//--------- GNN_Update_Function---node_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_node_blockmlplinear_0w0 = std::vector<float>(60);
float * tensor_node_blockmlplinear_0w0 = fTensor_node_blockmlplinear_0w0.data();
std::vector<float> fTensor_node_blockmlplinear_0b0 = std::vector<float>(6);
float * tensor_node_blockmlplinear_0b0 = fTensor_node_blockmlplinear_0b0.data();

// --- Positioning intermediate tensor memory --//--- declare the dynamic tensors
float * tensor_node_updateRelu1 = nullptr;
float * tensor_node_updateGemm1 = nullptr;
float * tensor_node_updateInputConcat = nullptr;
//--- dynamic tensors pool
std::vector<char> fDynamicMemoryPool;


size_t fNum_nodes;


Session(std::string filename ="wider.dat",
        size_t num_nodes = 5) {


   fNum_nodes = num_nodes;

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   f.seekg(697);
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_node_blockmlplinear_0w0, "tensor_node_blockmlplinear_0w0", 60);
   ReadTensorFromStream(f, tensor_node_blockmlplinear_0b0, "tensor_node_blockmlplinear_0b0", 6);
   f.close();

//  dynamic tensor memory management
   std::vector<TMVA::Experimental::SOFIE::TensorLifeInfo> dynamicTensorInfos;
   dynamicTensorInfos.reserve(3);
   dynamicTensorInfos.push_back( {0, 2, 4* (num_nodes * 10) }); // tensor_node_updateInputConcat
   dynamicTensorInfos.push_back( {1, 3, 4* (num_nodes * 6) }); // tensor_node_updateGemm1

   auto memory_result = OrganizeMemory(dynamicTensorInfos);

//  allocating now the memory
   fDynamicMemoryPool = std::vector<char>(memory_result.total_bytes);
   int idx = 0;
   tensor_node_updateInputConcat = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_node_updateGemm1 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
}



std::vector<float> infer(size_t num_nodes,float const* tensor_edge,float const* tensor_node,float const* tensor_global){
   std::vector<float > output_tensor_node_updateRelu1(num_nodes * 6);
   if (num_nodes > fNum_nodes) {
      throw std::runtime_error("TMVA-SOFIE: dynamic input tensor shape parameter num_nodes exceeds the initialized maximum allowed shape.");
   }
   doInfer(*this, num_nodes,tensor_edge,tensor_node,tensor_global, output_tensor_node_updateRelu1.data() );
   output_tensor_node_updateRelu1.resize(num_nodes * 6);
   return {output_tensor_node_updateRelu1};
}
inline void doInfer(Session const &session, size_t num_nodes,float const* tensor_edge,float const* tensor_node,float const* tensor_global, float *tensor_node_updateRelu1 ) {


//--------- Concat op_0 --> node_updateInputConcat  { num_nodes , 10 }
   for (size_t i0 = 0; i0 < num_nodes; ++i0) {
         int idxOut = 10*i0;
         int idxIn0 = 4*i0;
         for (size_t iC = 0; iC < 4; ++iC) {
            tensor_node_updateInputConcat[idxOut+iC] = tensor_edge[idxIn0+iC];
         }
         idxOut += 4;
         int idxIn1 = 4*i0;
         for (size_t iC = 0; iC < 4; ++iC) {
            tensor_node_updateInputConcat[idxOut+iC] = tensor_node[idxIn1+iC];
         }
         idxOut += 4;
         int idxIn2 = 2*i0;
         for (size_t iC = 0; iC < 2; ++iC) {
            tensor_node_updateInputConcat[idxOut+iC] = tensor_global[idxIn2+iC];
         }
   }

//--------- Gemm op_1 { num_nodes , 10 } * { 10 , 6 } -> { num_nodes , 6 }
   for (size_t j = 0; j < num_nodes; j++) { 
      size_t y_index = 6 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_node_updateGemm1 + y_index, tensor_node_blockmlplinear_0b0, 6);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_node_updateGemm1, false, false, 6, num_nodes, 10, 1, tensor_node_blockmlplinear_0w0, tensor_node_updateInputConcat, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_nodes * 6 ; id++){
      tensor_node_updateRelu1[id] = ((tensor_node_updateGemm1[id] > 0 )? tensor_node_updateGemm1[id] : 0);
   }

}
};
}


namespace Global_Update{
struct Session {

//--------- GNN_Update_Function---global_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_global_blockmlplinear_0w0 = std::vector<float>(60);
float * tensor_global_blockmlplinear_0w0 = fTensor_global_blockmlplinear_0w0.data();
std::vector<float> fTensor_global_blockmlplinear_1w0 = std::vector<float>(15);
float * tensor_global_blockmlplinear_1w0 = fTensor_global_blockmlplinear_1w0.data();
std::vector<float> fTensor_global_blockmlplinear_1b0 = std::vector<float>(3);
float * tensor_global_blockmlplinear_1b0 = fTensor_global_blockmlplinear_1b0.data();
std::vector<float> fTensor_global_blockmlplinear_0b0 = std::vector<float>(5);
float * tensor_global_blockmlplinear_0b0 = fTensor_global_blockmlplinear_0b0.data();

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(68);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor global_updateInputConcat with size 48 bytes
float* tensor_global_updateInputConcat = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor global_updateGemm0 with size 20 bytes
float* tensor_global_updateGemm0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 48);

 // Allocating memory for intermediate tensor global_updateRelu0 with size 20 bytes
float* tensor_global_updateRelu0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 28);

 // Allocating memory for intermediate tensor global_updateGemm2 with size 12 bytes
float* tensor_global_updateGemm2 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 16);


Session(std::string filename ="wider.dat") {

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   f.seekg(1531);
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_global_blockmlplinear_0w0, "tensor_global_blockmlplinear_0w0", 60);
   ReadTensorFromStream(f, tensor_global_blockmlplinear_1w0, "tensor_global_blockmlplinear_1w0", 15);
   ReadTensorFromStream(f, tensor_global_blockmlplinear_1b0, "tensor_global_blockmlplinear_1b0", 3);
   ReadTensorFromStream(f, tensor_global_blockmlplinear_0b0, "tensor_global_blockmlplinear_0b0", 5);
   f.close();

}



std::vector<float> infer(float const* tensor_edge,float const* tensor_node,float const* tensor_global){
   std::vector<float > output_tensor_global_updateGemm2(3);
   doInfer(*this, tensor_edge,tensor_node,tensor_global, output_tensor_global_updateGemm2.data() );
   return {output_tensor_global_updateGemm2};
}
inline void doInfer(Session const &session, float const* tensor_edge,float const* tensor_node,float const* tensor_global, float *tensor_global_updateGemm2 ) {


//--------- Concat op_0 --> global_updateInputConcat  { 1 , 12 }
   TMVA::Experimental::SOFIE::Copy(tensor_global_updateInputConcat, tensor_edge, 4);
   TMVA::Experimental::SOFIE::Copy(tensor_global_updateInputConcat + 4, tensor_node, 6);
   TMVA::Experimental::SOFIE::Copy(tensor_global_updateInputConcat + 4 + 6, tensor_global, 2);

//--------- Gemm op_1 { 1 , 12 } * { 12 , 5 } -> { 1 , 5 }
   for (size_t j = 0; j < 1; j++) { 
      size_t y_index = 5 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_global_updateGemm0 + y_index, tensor_global_blockmlplinear_0b0, 5);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_global_updateGemm0, false, false, 5, 1, 12, 1, tensor_global_blockmlplinear_0w0, tensor_global_updateInputConcat, 1,nullptr);

//------ RELU
   for (int id = 0; id < 5 ; id++){
      tensor_global_updateRelu0[id] = ((tensor_global_updateGemm0[id] > 0 )? tensor_global_updateGemm0[id] : 0);
   }

//--------- Gemm op_3 { 1 , 5 } * { 5 , 3 } -> { 1 , 3 }
   for (size_t j = 0; j < 1; j++) { 
      size_t y_index = 3 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_global_updateGemm2 + y_index, tensor_global_blockmlplinear_1b0, 3);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_global_updateGemm2, false, false, 3, 1, 5, 1, tensor_global_blockmlplinear_1w0, tensor_global_updateRelu0, 1,nullptr);

}
};
}

//--------- GNN_Aggregate_Function---Aggregate_by_Sum
std::vector<float> Aggregate_by_Sum(const int& num_features, const std::vector<float*>& inputs){
	std::vector<float> result(num_features,0);
	for(auto &it:inputs){
		std::transform(result.begin(), result.end(), it, result.begin(), std::plus<float>());
	}
	return result;
}

struct Session {

// Instantiating session objects for graph components
Edge_Update::Session edge_update;
Node_Update::Session node_update;
Global_Update::Session global_update;

std::vector<float> fEdgeUpdates = std::vector<float>(7*4);


std::vector<float> fNodeUpdates = std::vector<float>(5*6);

// input vectors for edge update
std::vector<float> fEdgeInputs = std::vector<float>(7*3);
std::vector<float> fRecNodeInputs = std::vector<float>(7*4);
std::vector<float> fSndNodeInputs = std::vector<float>(7*4);
std::vector<float> fGlobInputs = std::vector<float>(7*2);


// input vectors for node update
std::vector<float> fNodeInputs = std::vector<float>(5*4);
std::vector<float> fNodeEdgeAggregate = std::vector<float>(5*4, 0);
std::vector<float> fNodeAggregateTemp;

void infer(TMVA::Experimental::SOFIE::GNN_Data& input_graph){

// --- Edge Update ---
size_t n_edges = input_graph.edge_data.GetShape()[0];
if (n_edges > 7)
   throw std::runtime_error("Number of input edges larger than 7" );

auto receivers = input_graph.edge_index.GetData();
auto senders = input_graph.edge_index.GetData() + n_edges;
for (size_t k = 0; k < n_edges; k++) { 
   std::copy(input_graph.edge_data.GetData() + k * 3, input_graph.edge_data.GetData() + (k + 1) * 3, fEdgeInputs.begin() + k * 3);
   std::copy(input_graph.node_data.GetData() + receivers[k] * 4, input_graph.node_data.GetData() + (receivers[k] + 1) * 4, fRecNodeInputs.begin() + k * 4);
   std::copy(input_graph.node_data.GetData() + senders[k] * 4, input_graph.node_data.GetData() + (senders[k] + 1) * 4, fSndNodeInputs.begin() + k * 4);
   std::copy(input_graph.global_data.GetData(), input_graph.global_data.GetData() + 2, fGlobInputs.begin() + k * 2);
}
fEdgeUpdates = edge_update.infer(n_edges,fEdgeInputs.data(), fRecNodeInputs.data(), fSndNodeInputs.data(), fGlobInputs.data());

//  resize edge graph data since output feature size is not equal to input size
input_graph.edge_data = input_graph.edge_data.Resize({n_edges, 4});

for (size_t k = 0; k < n_edges; k++) { 
   std::copy(fEdgeUpdates.begin()+ k * 4, fEdgeUpdates.begin()+ (k+1) * 4,input_graph.edge_data.GetData() + k * 4);
}



// --- Node Update ---
size_t n_nodes = input_graph.node_data.GetShape()[0];
for (size_t k = 0; k < n_nodes; k++) { 
   std::copy(input_graph.node_data.GetData() + k * 4, input_graph.node_data.GetData() + (k + 1) * 4, fNodeInputs.begin() + k * 4);
}

std::fill(fNodeEdgeAggregate.begin(), fNodeEdgeAggregate.end(), 0.);

// resize global vector feature to number of nodes if needed
if (n_nodes > n_edges) {
   fGlobInputs.resize( n_nodes * 2);
   for (size_t k = n_edges; k < n_nodes; k++)
      std::copy(fGlobInputs.begin(), fGlobInputs.begin() + 2 , fGlobInputs.begin() + k * 2);
}

// aggregate edges going to a node
for (size_t j = 0; j < n_nodes; j++) {
   std::vector<float *> edgesData; edgesData.reserve( int(n_edges/n_nodes) +1);
   for (size_t k = 0; k < n_edges; k++) {
      if (receivers[k] == j) 
         edgesData.emplace_back(input_graph.edge_data.GetData() + k * 4);
   }
   fNodeAggregateTemp = Aggregate_by_Sum(4,edgesData);
   std::copy(fNodeAggregateTemp.begin(), fNodeAggregateTemp.end(), fNodeEdgeAggregate.begin() + 4 * j);
}

fNodeUpdates = node_update.infer(n_nodes,fNodeEdgeAggregate.data(),fNodeInputs.data(),fGlobInputs.data());

//  resize node graph data since output feature size is not equal to input size
input_graph.node_data = input_graph.node_data.Resize({n_nodes, 6});

for (size_t k = 0; k < n_nodes; k++) { 
   std::copy(fNodeUpdates.begin()+ k * 6, fNodeUpdates.begin() + (k+1) * 6,input_graph.node_data.GetData() + k * 6);
}

std::vector<float *> allEdgesData; allEdgesData.reserve(n_edges);
for (size_t k = 0; k < n_edges; k++) {
   allEdgesData.emplace_back(input_graph.edge_data.GetData() + k * 4);
}
std::vector<float *> allNodesData; allNodesData.reserve(n_nodes);
for (size_t k = 0; k < n_nodes; k++) {
   allNodesData.emplace_back(input_graph.node_data.GetData() + k * 6);
}

// --- Global Update ---
std::vector<float> Edge_Global_Aggregate = Aggregate_by_Sum(4,allEdgesData);
std::vector<float> Node_Global_Aggregate = Aggregate_by_Sum(6,allNodesData);
std::vector<float> Global_Data = global_update.infer(Edge_Global_Aggregate.data(),Node_Global_Aggregate.data(),input_graph.global_data.GetData());
//  resize global graph data since output feature size is not equal to input size
input_graph.global_data = input_graph.global_data.Resize({3});

std::copy(Global_Data.begin(), Global_Data.end(), input_graph.global_data.GetData());
}
};
} //TMVA_SOFIE_wider

#endif  // TMVA_SOFIE_ROOT_TMVA_SOFIE_WIDER

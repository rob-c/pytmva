//Code generated automatically by TMVA for Inference of Model file [encoder] at [Sat Dec 12 23:38:38 2026] 

#ifndef ROOT_TMVA_SOFIE_ENCODER
#define ROOT_TMVA_SOFIE_ENCODER

#include <cmath>
#include <algorithm>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>

namespace TMVA_SOFIE_encoder{
namespace BLAS{
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS


namespace Edge_Update{
struct Session {

//--------- GNN_Update_Function---edge_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_edgemlplinear_1w0 = std::vector<float>(30);
float * tensor_edgemlplinear_1w0 = fTensor_edgemlplinear_1w0.data();
std::vector<float> fTensor_edgemlplinear_1b0 = std::vector<float>(5);
float * tensor_edgemlplinear_1b0 = fTensor_edgemlplinear_1b0.data();
std::vector<float> fTensor_edgemlplinear_0w0 = std::vector<float>(18);
float * tensor_edgemlplinear_0w0 = fTensor_edgemlplinear_0w0.data();
std::vector<float> fTensor_edgemlplinear_0b0 = std::vector<float>(6);
float * tensor_edgemlplinear_0b0 = fTensor_edgemlplinear_0b0.data();

// --- Positioning intermediate tensor memory --//--- declare the dynamic tensors
float * tensor_edge_updateGemm2 = nullptr;
float * tensor_edge_updateRelu2 = nullptr;
float * tensor_edge_updateRelu0 = nullptr;
float * tensor_edge_updateGemm0 = nullptr;
//--- dynamic tensors pool
std::vector<char> fDynamicMemoryPool;


size_t fNum_edges;


Session(std::string filename ="encoder.dat",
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
   ReadTensorFromStream(f, tensor_edgemlplinear_1w0, "tensor_edgemlplinear_1w0", 30);
   ReadTensorFromStream(f, tensor_edgemlplinear_1b0, "tensor_edgemlplinear_1b0", 5);
   ReadTensorFromStream(f, tensor_edgemlplinear_0w0, "tensor_edgemlplinear_0w0", 18);
   ReadTensorFromStream(f, tensor_edgemlplinear_0b0, "tensor_edgemlplinear_0b0", 6);
   f.close();

//  dynamic tensor memory management
   std::vector<TMVA::Experimental::SOFIE::TensorLifeInfo> dynamicTensorInfos;
   dynamicTensorInfos.reserve(4);
   dynamicTensorInfos.push_back( {0, 2, 4* (num_edges * 6) }); // tensor_edge_updateGemm0
   dynamicTensorInfos.push_back( {1, 3, 4* (num_edges * 6) }); // tensor_edge_updateRelu0
   dynamicTensorInfos.push_back( {2, 4, 4* (num_edges * 5) }); // tensor_edge_updateGemm2

   auto memory_result = OrganizeMemory(dynamicTensorInfos);

//  allocating now the memory
   fDynamicMemoryPool = std::vector<char>(memory_result.total_bytes);
   int idx = 0;
   tensor_edge_updateGemm0 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_edge_updateRelu0 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_edge_updateGemm2 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
}



std::vector<float> infer(size_t num_edges,float const* tensor_edge){
   std::vector<float > output_tensor_edge_updateRelu2(num_edges * 5);
   if (num_edges > fNum_edges) {
      throw std::runtime_error("TMVA-SOFIE: dynamic input tensor shape parameter num_edges exceeds the initialized maximum allowed shape.");
   }
   doInfer(*this, num_edges,tensor_edge, output_tensor_edge_updateRelu2.data() );
   output_tensor_edge_updateRelu2.resize(num_edges * 5);
   return {output_tensor_edge_updateRelu2};
}
inline void doInfer(Session const &session, size_t num_edges,float const* tensor_edge, float *tensor_edge_updateRelu2 ) {


//--------- Gemm op_0 { num_edges , 3 } * { 3 , 6 } -> { num_edges , 6 }
   for (size_t j = 0; j < num_edges; j++) { 
      size_t y_index = 6 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_edge_updateGemm0 + y_index, tensor_edgemlplinear_0b0, 6);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_edge_updateGemm0, false, false, 6, num_edges, 3, 1, tensor_edgemlplinear_0w0, tensor_edge, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_edges * 6 ; id++){
      tensor_edge_updateRelu0[id] = ((tensor_edge_updateGemm0[id] > 0 )? tensor_edge_updateGemm0[id] : 0);
   }

//--------- Gemm op_2 { num_edges , 6 } * { 6 , 5 } -> { num_edges , 5 }
   for (size_t j = 0; j < num_edges; j++) { 
      size_t y_index = 5 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_edge_updateGemm2 + y_index, tensor_edgemlplinear_1b0, 5);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_edge_updateGemm2, false, false, 5, num_edges, 6, 1, tensor_edgemlplinear_1w0, tensor_edge_updateRelu0, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_edges * 5 ; id++){
      tensor_edge_updateRelu2[id] = ((tensor_edge_updateGemm2[id] > 0 )? tensor_edge_updateGemm2[id] : 0);
   }

}
};
}


namespace Node_Update{
struct Session {

//--------- GNN_Update_Function---node_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_nodemlplinear_1w0 = std::vector<float>(30);
float * tensor_nodemlplinear_1w0 = fTensor_nodemlplinear_1w0.data();
std::vector<float> fTensor_nodemlplinear_1b0 = std::vector<float>(5);
float * tensor_nodemlplinear_1b0 = fTensor_nodemlplinear_1b0.data();
std::vector<float> fTensor_nodemlplinear_0w0 = std::vector<float>(24);
float * tensor_nodemlplinear_0w0 = fTensor_nodemlplinear_0w0.data();
std::vector<float> fTensor_nodemlplinear_0b0 = std::vector<float>(6);
float * tensor_nodemlplinear_0b0 = fTensor_nodemlplinear_0b0.data();

// --- Positioning intermediate tensor memory --//--- declare the dynamic tensors
float * tensor_node_updateRelu2 = nullptr;
float * tensor_node_updateGemm2 = nullptr;
float * tensor_node_updateRelu0 = nullptr;
float * tensor_node_updateGemm0 = nullptr;
//--- dynamic tensors pool
std::vector<char> fDynamicMemoryPool;


size_t fNum_nodes;


Session(std::string filename ="encoder.dat",
        size_t num_nodes = 5) {


   fNum_nodes = num_nodes;

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   f.seekg(804);
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_nodemlplinear_1w0, "tensor_nodemlplinear_1w0", 30);
   ReadTensorFromStream(f, tensor_nodemlplinear_1b0, "tensor_nodemlplinear_1b0", 5);
   ReadTensorFromStream(f, tensor_nodemlplinear_0w0, "tensor_nodemlplinear_0w0", 24);
   ReadTensorFromStream(f, tensor_nodemlplinear_0b0, "tensor_nodemlplinear_0b0", 6);
   f.close();

//  dynamic tensor memory management
   std::vector<TMVA::Experimental::SOFIE::TensorLifeInfo> dynamicTensorInfos;
   dynamicTensorInfos.reserve(4);
   dynamicTensorInfos.push_back( {0, 2, 4* (num_nodes * 6) }); // tensor_node_updateGemm0
   dynamicTensorInfos.push_back( {1, 3, 4* (num_nodes * 6) }); // tensor_node_updateRelu0
   dynamicTensorInfos.push_back( {2, 4, 4* (num_nodes * 5) }); // tensor_node_updateGemm2

   auto memory_result = OrganizeMemory(dynamicTensorInfos);

//  allocating now the memory
   fDynamicMemoryPool = std::vector<char>(memory_result.total_bytes);
   int idx = 0;
   tensor_node_updateGemm0 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_node_updateRelu0 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_node_updateGemm2 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
}



std::vector<float> infer(size_t num_nodes,float const* tensor_node){
   std::vector<float > output_tensor_node_updateRelu2(num_nodes * 5);
   if (num_nodes > fNum_nodes) {
      throw std::runtime_error("TMVA-SOFIE: dynamic input tensor shape parameter num_nodes exceeds the initialized maximum allowed shape.");
   }
   doInfer(*this, num_nodes,tensor_node, output_tensor_node_updateRelu2.data() );
   output_tensor_node_updateRelu2.resize(num_nodes * 5);
   return {output_tensor_node_updateRelu2};
}
inline void doInfer(Session const &session, size_t num_nodes,float const* tensor_node, float *tensor_node_updateRelu2 ) {


//--------- Gemm op_0 { num_nodes , 4 } * { 4 , 6 } -> { num_nodes , 6 }
   for (size_t j = 0; j < num_nodes; j++) { 
      size_t y_index = 6 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_node_updateGemm0 + y_index, tensor_nodemlplinear_0b0, 6);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_node_updateGemm0, false, false, 6, num_nodes, 4, 1, tensor_nodemlplinear_0w0, tensor_node, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_nodes * 6 ; id++){
      tensor_node_updateRelu0[id] = ((tensor_node_updateGemm0[id] > 0 )? tensor_node_updateGemm0[id] : 0);
   }

//--------- Gemm op_2 { num_nodes , 6 } * { 6 , 5 } -> { num_nodes , 5 }
   for (size_t j = 0; j < num_nodes; j++) { 
      size_t y_index = 5 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_node_updateGemm2 + y_index, tensor_nodemlplinear_1b0, 5);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_node_updateGemm2, false, false, 5, num_nodes, 6, 1, tensor_nodemlplinear_1w0, tensor_node_updateRelu0, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_nodes * 5 ; id++){
      tensor_node_updateRelu2[id] = ((tensor_node_updateGemm2[id] > 0 )? tensor_node_updateGemm2[id] : 0);
   }

}
};
}


namespace Global_Update{
struct Session {

//--------- GNN_Update_Function---global_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_wholemlplinear_1b0 = std::vector<float>(5);
float * tensor_wholemlplinear_1b0 = fTensor_wholemlplinear_1b0.data();
std::vector<float> fTensor_wholemlplinear_0w0 = std::vector<float>(12);
float * tensor_wholemlplinear_0w0 = fTensor_wholemlplinear_0w0.data();
std::vector<float> fTensor_wholemlplinear_1w0 = std::vector<float>(30);
float * tensor_wholemlplinear_1w0 = fTensor_wholemlplinear_1w0.data();
std::vector<float> fTensor_wholemlplinear_0b0 = std::vector<float>(6);
float * tensor_wholemlplinear_0b0 = fTensor_wholemlplinear_0b0.data();

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(48);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor global_updateGemm0 with size 24 bytes
float* tensor_global_updateGemm0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor global_updateRelu0 with size 24 bytes
float* tensor_global_updateRelu0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 24);

 // Allocating memory for intermediate tensor global_updateGemm2 with size 20 bytes
float* tensor_global_updateGemm2 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 4);

 // Allocating memory for intermediate tensor global_updateRelu2 with size 20 bytes
float* tensor_global_updateRelu2 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 28);


Session(std::string filename ="encoder.dat") {

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   f.seekg(1657);
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_wholemlplinear_1b0, "tensor_wholemlplinear_1b0", 5);
   ReadTensorFromStream(f, tensor_wholemlplinear_0w0, "tensor_wholemlplinear_0w0", 12);
   ReadTensorFromStream(f, tensor_wholemlplinear_1w0, "tensor_wholemlplinear_1w0", 30);
   ReadTensorFromStream(f, tensor_wholemlplinear_0b0, "tensor_wholemlplinear_0b0", 6);
   f.close();

}



std::vector<float> infer(float const* tensor_global){
   std::vector<float > output_tensor_global_updateRelu2(5);
   doInfer(*this, tensor_global, output_tensor_global_updateRelu2.data() );
   return {output_tensor_global_updateRelu2};
}
inline void doInfer(Session const &session, float const* tensor_global, float *tensor_global_updateRelu2 ) {


//--------- Gemm op_0 { 1 , 2 } * { 2 , 6 } -> { 1 , 6 }
   for (size_t j = 0; j < 1; j++) { 
      size_t y_index = 6 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_global_updateGemm0 + y_index, tensor_wholemlplinear_0b0, 6);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_global_updateGemm0, false, false, 6, 1, 2, 1, tensor_wholemlplinear_0w0, tensor_global, 1,nullptr);

//------ RELU
   for (int id = 0; id < 6 ; id++){
      tensor_global_updateRelu0[id] = ((tensor_global_updateGemm0[id] > 0 )? tensor_global_updateGemm0[id] : 0);
   }

//--------- Gemm op_2 { 1 , 6 } * { 6 , 5 } -> { 1 , 5 }
   for (size_t j = 0; j < 1; j++) { 
      size_t y_index = 5 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_global_updateGemm2 + y_index, tensor_wholemlplinear_1b0, 5);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_global_updateGemm2, false, false, 5, 1, 6, 1, tensor_wholemlplinear_1w0, tensor_global_updateRelu0, 1,nullptr);

//------ RELU
   for (int id = 0; id < 5 ; id++){
      tensor_global_updateRelu2[id] = ((tensor_global_updateGemm2[id] > 0 )? tensor_global_updateGemm2[id] : 0);
   }

}
};
}
struct Session {

// Instantiating session objects for graph components
Edge_Update::Session edge_update;
std::vector<float> fEdgeInputs = std::vector<float>(7*3);
Node_Update::Session node_update;
std::vector<float> fNodeInputs = std::vector<float>(5*4);
Global_Update::Session global_update;


void infer(TMVA::Experimental::SOFIE::GNN_Data& input_graph){

// --- Edge Update ---
size_t n_edges = input_graph.edge_data.GetShape()[0];
for (size_t k = 0; k < n_edges; k++) { 
   std::copy(input_graph.edge_data.GetData() + k * 3, input_graph.edge_data.GetData() + (k + 1) * 3, fEdgeInputs.begin() + k * 3);
}
auto edgeUpdates = edge_update.infer(n_edges,fEdgeInputs.data());

//  resize edge graph data since output feature size is not equal to input size
input_graph.edge_data = input_graph.edge_data.Resize({ n_edges, 5});

for (size_t k = 0; k < n_edges; k++) { 
   std::copy(edgeUpdates.begin()+ k * 5, edgeUpdates.begin()+ (k+1) * 5,input_graph.edge_data.GetData() + k * 5);
}


// --- Node Update ---
size_t n_nodes = input_graph.node_data.GetShape()[0];
for (size_t k = 0; k < n_nodes; k++) { 
   std::copy(input_graph.node_data.GetData() + k * 4, input_graph.node_data.GetData() + (k + 1) * 4, fNodeInputs.begin() + k * 4);
}
auto nodeUpdates = node_update.infer(n_nodes,fNodeInputs.data());

//  resize node graph data since output feature size is not equal to input size
input_graph.node_data = input_graph.node_data.Resize({ n_nodes, 5});

for (size_t k = 0; k < n_nodes; k++) { 
   std::copy(nodeUpdates.begin()+ k * 5, nodeUpdates.begin() + (k+1) * 5,input_graph.node_data.GetData() + k * 5);
}


// --- Global Update ---
std::vector<float> Global_Data = global_update.infer(input_graph.global_data.GetData());

//  resize global graph data since output feature size is not equal to input size
input_graph.global_data = input_graph.global_data.Resize({5});

std::copy(Global_Data.begin(), Global_Data.end(), input_graph.global_data.GetData());
}
};
} //TMVA_SOFIE_encoder

#endif  // TMVA_SOFIE_ROOT_TMVA_SOFIE_ENCODER

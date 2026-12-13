//Code generated automatically by TMVA for Inference of Model file [edges] at [Sat Dec 12 23:38:39 2026] 

#ifndef ROOT_TMVA_SOFIE_EDGES
#define ROOT_TMVA_SOFIE_EDGES

#include <cmath>
#include <algorithm>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>

namespace TMVA_SOFIE_edges{
namespace BLAS{
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS


namespace Edge_Update{
struct Session {

//--------- GNN_Update_Function---edge_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_edgemlplinear_0w0 = std::vector<float>(6);
float * tensor_edgemlplinear_0w0 = fTensor_edgemlplinear_0w0.data();
std::vector<float> fTensor_edgemlplinear_0b0 = std::vector<float>(2);
float * tensor_edgemlplinear_0b0 = fTensor_edgemlplinear_0b0.data();

// --- Positioning intermediate tensor memory --//--- declare the dynamic tensors
float * tensor_edge_updateRelu1 = nullptr;
float * tensor_edge_updateGemm1 = nullptr;
//--- dynamic tensors pool
std::vector<char> fDynamicMemoryPool;


size_t fNum_edges;


Session(std::string filename ="edges.dat",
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
   ReadTensorFromStream(f, tensor_edgemlplinear_0w0, "tensor_edgemlplinear_0w0", 6);
   ReadTensorFromStream(f, tensor_edgemlplinear_0b0, "tensor_edgemlplinear_0b0", 2);
   f.close();

//  dynamic tensor memory management
   std::vector<TMVA::Experimental::SOFIE::TensorLifeInfo> dynamicTensorInfos;
   dynamicTensorInfos.reserve(2);
   dynamicTensorInfos.push_back( {0, 2, 4* (num_edges * 2) }); // tensor_edge_updateGemm1

   auto memory_result = OrganizeMemory(dynamicTensorInfos);

//  allocating now the memory
   fDynamicMemoryPool = std::vector<char>(memory_result.total_bytes);
   int idx = 0;
   tensor_edge_updateGemm1 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
}



std::vector<float> infer(size_t num_edges,float const* tensor_edge){
   std::vector<float > output_tensor_edge_updateRelu1(num_edges * 2);
   if (num_edges > fNum_edges) {
      throw std::runtime_error("TMVA-SOFIE: dynamic input tensor shape parameter num_edges exceeds the initialized maximum allowed shape.");
   }
   doInfer(*this, num_edges,tensor_edge, output_tensor_edge_updateRelu1.data() );
   output_tensor_edge_updateRelu1.resize(num_edges * 2);
   return {output_tensor_edge_updateRelu1};
}
inline void doInfer(Session const &session, size_t num_edges,float const* tensor_edge, float *tensor_edge_updateRelu1 ) {


//--------- Gemm op_0 { num_edges , 3 } * { 3 , 2 } -> { num_edges , 2 }
   for (size_t j = 0; j < num_edges; j++) { 
      size_t y_index = 2 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_edge_updateGemm1 + y_index, tensor_edgemlplinear_0b0, 2);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_edge_updateGemm1, false, false, 2, num_edges, 3, 1, tensor_edgemlplinear_0w0, tensor_edge, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_edges * 2 ; id++){
      tensor_edge_updateRelu1[id] = ((tensor_edge_updateGemm1[id] > 0 )? tensor_edge_updateGemm1[id] : 0);
   }

}
};
}
struct Session {

// Instantiating session objects for graph components
Edge_Update::Session edge_update;
std::vector<float> fEdgeInputs = std::vector<float>(7*3);

void infer(TMVA::Experimental::SOFIE::GNN_Data& input_graph){

// --- Edge Update ---
size_t n_edges = input_graph.edge_data.GetShape()[0];
for (size_t k = 0; k < n_edges; k++) { 
   std::copy(input_graph.edge_data.GetData() + k * 3, input_graph.edge_data.GetData() + (k + 1) * 3, fEdgeInputs.begin() + k * 3);
}
auto edgeUpdates = edge_update.infer(n_edges,fEdgeInputs.data());

//  resize edge graph data since output feature size is not equal to input size
input_graph.edge_data = input_graph.edge_data.Resize({ n_edges, 2});

for (size_t k = 0; k < n_edges; k++) { 
   std::copy(edgeUpdates.begin()+ k * 2, edgeUpdates.begin()+ (k+1) * 2,input_graph.edge_data.GetData() + k * 2);
}

}
};
} //TMVA_SOFIE_edges

#endif  // TMVA_SOFIE_ROOT_TMVA_SOFIE_EDGES

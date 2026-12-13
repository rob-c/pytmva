//Code generated automatically by TMVA for Inference of Model file [whole.net] at [Sat Dec 12 23:38:39 2026] 

#ifndef ROOT_TMVA_SOFIE_WHOLE
#define ROOT_TMVA_SOFIE_WHOLE

#include <cmath>
#include <algorithm>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>

namespace TMVA_SOFIE_whole{
namespace BLAS{
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS


namespace Global_Update{
struct Session {

//--------- GNN_Update_Function---global_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_wholemlplinear_0w0 = std::vector<float>(8);
float * tensor_wholemlplinear_0w0 = fTensor_wholemlplinear_0w0.data();
std::vector<float> fTensor_wholemlplinear_0b0 = std::vector<float>(4);
float * tensor_wholemlplinear_0b0 = fTensor_wholemlplinear_0b0.data();

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(32);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor global_updateGemm1 with size 16 bytes
float* tensor_global_updateGemm1 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor global_updateRelu1 with size 16 bytes
float* tensor_global_updateRelu1 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 16);


Session(std::string filename ="whole.dat") {

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   f.seekg(0);
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_wholemlplinear_0w0, "tensor_wholemlplinear_0w0", 8);
   ReadTensorFromStream(f, tensor_wholemlplinear_0b0, "tensor_wholemlplinear_0b0", 4);
   f.close();

}



std::vector<float> infer(float const* tensor_global){
   std::vector<float > output_tensor_global_updateRelu1(4);
   doInfer(*this, tensor_global, output_tensor_global_updateRelu1.data() );
   return {output_tensor_global_updateRelu1};
}
inline void doInfer(Session const &session, float const* tensor_global, float *tensor_global_updateRelu1 ) {


//--------- Gemm op_0 { 1 , 2 } * { 2 , 4 } -> { 1 , 4 }
   for (size_t j = 0; j < 1; j++) { 
      size_t y_index = 4 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_global_updateGemm1 + y_index, tensor_wholemlplinear_0b0, 4);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_global_updateGemm1, false, false, 4, 1, 2, 1, tensor_wholemlplinear_0w0, tensor_global, 1,nullptr);

//------ RELU
   for (int id = 0; id < 4 ; id++){
      tensor_global_updateRelu1[id] = ((tensor_global_updateGemm1[id] > 0 )? tensor_global_updateGemm1[id] : 0);
   }

}
};
}
struct Session {

// Instantiating session objects for graph components
Global_Update::Session global_update;


void infer(TMVA::Experimental::SOFIE::GNN_Data& input_graph){

// --- Global Update ---
std::vector<float> Global_Data = global_update.infer(input_graph.global_data.GetData());

//  resize global graph data since output feature size is not equal to input size
input_graph.global_data = input_graph.global_data.Resize({4});

std::copy(Global_Data.begin(), Global_Data.end(), input_graph.global_data.GetData());
}
};
} //TMVA_SOFIE_whole

#endif  // TMVA_SOFIE_ROOT_TMVA_SOFIE_WHOLE

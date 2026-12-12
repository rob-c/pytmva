//Code generated automatically by TMVA for Inference of Model file [Linear_16.onnx] at [Sat Dec 12 22:17:16 2026] 

#ifndef ROOT_TMVA_SOFIE_LINEAR_16
#define ROOT_TMVA_SOFIE_LINEAR_16

#include <algorithm>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>

namespace TMVA_SOFIE_Linear_16{
namespace BLAS{
	extern "C" void sgemv_(const char * trans, const int * m, const int * n, const float * alpha, const float * A,
	                       const int * lda, const float * X, const int * incx, const float * beta, const float * Y, const int * incy);
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS
struct Session;
inline void doInfer(Session const &session, float const* tensor_input1, float *tensor_39 );
struct Session {
// initialized (weights and constant) tensors
std::vector<float> fTensor_10bias = std::vector<float>(3);
float * tensor_10bias = fTensor_10bias.data();
std::vector<float> fTensor_8bias = std::vector<float>(7);
float * tensor_8bias = fTensor_8bias.data();
std::vector<float> fTensor_6weight = std::vector<float>(2500);
float * tensor_6weight = fTensor_6weight.data();
std::vector<float> fTensor_2weight = std::vector<float>(2500);
float * tensor_2weight = fTensor_2weight.data();
std::vector<float> fTensor_4bias = std::vector<float>(50);
float * tensor_4bias = fTensor_4bias.data();
std::vector<float> fTensor_2bias = std::vector<float>(50);
float * tensor_2bias = fTensor_2bias.data();
std::vector<float> fTensor_4weight = std::vector<float>(2500);
float * tensor_4weight = fTensor_4weight.data();
std::vector<float> fTensor_0bias = std::vector<float>(50);
float * tensor_0bias = fTensor_0bias.data();
std::vector<float> fTensor_10weight = std::vector<float>(21);
float * tensor_10weight = fTensor_10weight.data();
std::vector<float> fTensor_8weight = std::vector<float>(350);
float * tensor_8weight = fTensor_8weight.data();
std::vector<float> fTensor_6bias = std::vector<float>(50);
float * tensor_6bias = fTensor_6bias.data();
std::vector<float> fTensor_0weight = std::vector<float>(500);
float * tensor_0weight = fTensor_0weight.data();

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(1600);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor 21 with size 800 bytes
float* tensor_21 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor 22 with size 800 bytes
float* tensor_22 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 800);

 // Allocating memory for intermediate tensor 23 with size 800 bytes
float* tensor_23 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor 24 with size 800 bytes
float* tensor_24 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 800);

 // Allocating memory for intermediate tensor 25 with size 800 bytes
float* tensor_25 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor 26 with size 800 bytes
float* tensor_26 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 800);

 // Allocating memory for intermediate tensor 27 with size 800 bytes
float* tensor_27 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor 28 with size 800 bytes
float* tensor_28 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 800);

 // Allocating memory for intermediate tensor 29 with size 112 bytes
float* tensor_29 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 688);

 // Allocating memory for intermediate tensor 30 with size 112 bytes
float* tensor_30 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 576);

 // Allocating memory for intermediate tensor 39 with size 48 bytes
float* tensor_39 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 528);


Session(std::string filename ="Linear_16.dat") {

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_10bias, "tensor_10bias", 3);
   ReadTensorFromStream(f, tensor_8bias, "tensor_8bias", 7);
   ReadTensorFromStream(f, tensor_6weight, "tensor_6weight", 2500);
   ReadTensorFromStream(f, tensor_2weight, "tensor_2weight", 2500);
   ReadTensorFromStream(f, tensor_4bias, "tensor_4bias", 50);
   ReadTensorFromStream(f, tensor_2bias, "tensor_2bias", 50);
   ReadTensorFromStream(f, tensor_4weight, "tensor_4weight", 2500);
   ReadTensorFromStream(f, tensor_0bias, "tensor_0bias", 50);
   ReadTensorFromStream(f, tensor_10weight, "tensor_10weight", 21);
   ReadTensorFromStream(f, tensor_8weight, "tensor_8weight", 350);
   ReadTensorFromStream(f, tensor_6bias, "tensor_6bias", 50);
   ReadTensorFromStream(f, tensor_0weight, "tensor_0weight", 500);
   f.close();

}



std::vector<float> infer(float const* tensor_input1){
   std::vector<float > output_tensor_39(12);
   doInfer(*this, tensor_input1, output_tensor_39.data() );
   return {output_tensor_39};
}
};   // end of Session


// Input tensor dimensions
using TMVA::Experimental::SOFIE::SingleDim;
using TMVA::Experimental::SOFIE::TensorDims;
using TMVA::Experimental::SOFIE::makeDims;

constexpr std::array<SingleDim, 2> dim_input1{SingleDim{4}, SingleDim{10}};

constexpr std::array<TensorDims, 1> inputTensorDims{
   makeDims(dim_input1)
};

constexpr bool hasDynamicInputTensors{false};

inline void doInfer(Session const &session, float const* tensor_input1, float *tensor_39 ) {

    auto &tensor_0bias = session.tensor_0bias;
    auto &tensor_0weight = session.tensor_0weight;
    auto &tensor_10bias = session.tensor_10bias;
    auto &tensor_10weight = session.tensor_10weight;
    auto &tensor_21 = session.tensor_21;
    auto &tensor_22 = session.tensor_22;
    auto &tensor_23 = session.tensor_23;
    auto &tensor_24 = session.tensor_24;
    auto &tensor_25 = session.tensor_25;
    auto &tensor_26 = session.tensor_26;
    auto &tensor_27 = session.tensor_27;
    auto &tensor_28 = session.tensor_28;
    auto &tensor_29 = session.tensor_29;
    auto &tensor_2bias = session.tensor_2bias;
    auto &tensor_2weight = session.tensor_2weight;
    auto &tensor_30 = session.tensor_30;
    auto &tensor_4bias = session.tensor_4bias;
    auto &tensor_4weight = session.tensor_4weight;
    auto &tensor_6bias = session.tensor_6bias;
    auto &tensor_6weight = session.tensor_6weight;
    auto &tensor_8bias = session.tensor_8bias;
    auto &tensor_8weight = session.tensor_8weight;


//--------- Gemm op_0 { 4 , 10 } * { 50 , 10 } -> { 4 , 50 }
   for (size_t j = 0; j < 4; j++) { 
      size_t y_index = 50 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_21 + y_index, tensor_0bias, 50);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_21, true, false, 50, 4, 10, 1, tensor_0weight, tensor_input1, 1,nullptr);

//------ RELU
   for (int id = 0; id < 200 ; id++){
      tensor_22[id] = ((tensor_21[id] > 0 )? tensor_21[id] : 0);
   }

//--------- Gemm op_2 { 4 , 50 } * { 50 , 50 } -> { 4 , 50 }
   for (size_t j = 0; j < 4; j++) { 
      size_t y_index = 50 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_23 + y_index, tensor_2bias, 50);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_23, true, false, 50, 4, 50, 1, tensor_2weight, tensor_22, 1,nullptr);

//------ RELU
   for (int id = 0; id < 200 ; id++){
      tensor_24[id] = ((tensor_23[id] > 0 )? tensor_23[id] : 0);
   }

//--------- Gemm op_4 { 4 , 50 } * { 50 , 50 } -> { 4 , 50 }
   for (size_t j = 0; j < 4; j++) { 
      size_t y_index = 50 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_25 + y_index, tensor_4bias, 50);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_25, true, false, 50, 4, 50, 1, tensor_4weight, tensor_24, 1,nullptr);

//------ RELU
   for (int id = 0; id < 200 ; id++){
      tensor_26[id] = ((tensor_25[id] > 0 )? tensor_25[id] : 0);
   }

//--------- Gemm op_6 { 4 , 50 } * { 50 , 50 } -> { 4 , 50 }
   for (size_t j = 0; j < 4; j++) { 
      size_t y_index = 50 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_27 + y_index, tensor_6bias, 50);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_27, true, false, 50, 4, 50, 1, tensor_6weight, tensor_26, 1,nullptr);

//------ RELU
   for (int id = 0; id < 200 ; id++){
      tensor_28[id] = ((tensor_27[id] > 0 )? tensor_27[id] : 0);
   }

//--------- Gemm op_8 { 4 , 50 } * { 7 , 50 } -> { 4 , 7 }
   for (size_t j = 0; j < 4; j++) { 
      size_t y_index = 7 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_29 + y_index, tensor_8bias, 7);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_29, true, false, 7, 4, 50, 1, tensor_8weight, tensor_28, 1,nullptr);

//------ RELU
   for (int id = 0; id < 28 ; id++){
      tensor_30[id] = ((tensor_29[id] > 0 )? tensor_29[id] : 0);
   }

//--------- Gemm op_10 { 4 , 7 } * { 3 , 7 } -> { 4 , 3 }
   for (size_t j = 0; j < 4; j++) { 
      size_t y_index = 3 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_39 + y_index, tensor_10bias, 3);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_39, true, false, 3, 4, 7, 1, tensor_10weight, tensor_30, 1,nullptr);

}
} //TMVA_SOFIE_Linear_16

#endif  // ROOT_TMVA_SOFIE_LINEAR_16

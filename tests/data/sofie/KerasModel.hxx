//Code generated automatically by TMVA for Inference of Model file [KerasModel.keras] at [Sat Dec 12 22:17:16 202] 

#ifndef ROOT_TMVA_SOFIE_KERASMODEL
#define ROOT_TMVA_SOFIE_KERASMODEL

#include <algorithm>
#include <cmath>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>

namespace TMVA_SOFIE_KerasModel{
namespace BLAS{
	extern "C" void sgemv_(const char * trans, const int * m, const int * n, const float * alpha, const float * A,
	                       const int * lda, const float * X, const int * incx, const float * beta, const float * Y, const int * incy);
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS
struct Session;
inline void doInfer(Session const &session, float const* tensor_input_1, float *tensor_softmaxSoftmax0 );
struct Session {
// initialized (weights and constant) tensors
std::vector<float> fTensor_dense_3bias0 = std::vector<float>(2);
float * tensor_dense_3bias0 = fTensor_dense_3bias0.data();
std::vector<float> fTensor_dense_3kernel0 = std::vector<float>(16);
float * tensor_dense_3kernel0 = fTensor_dense_3kernel0.data();
std::vector<float> fTensor_dense_2bias0 = std::vector<float>(8);
float * tensor_dense_2bias0 = fTensor_dense_2bias0.data();
std::vector<float> fTensor_dense_2kernel0 = std::vector<float>(128);
float * tensor_dense_2kernel0 = fTensor_dense_2kernel0.data();
std::vector<float> fTensor_densekernel0 = std::vector<float>(128);
float * tensor_densekernel0 = fTensor_densekernel0.data();
std::vector<float> fTensor_dense_1bias0 = std::vector<float>(16);
float * tensor_dense_1bias0 = fTensor_dense_1bias0.data();
std::vector<float> fTensor_dense_1kernel0 = std::vector<float>(512);
float * tensor_dense_1kernel0 = fTensor_dense_1kernel0.data();
std::vector<float> fTensor_densebias0 = std::vector<float>(32);
float * tensor_densebias0 = fTensor_densebias0.data();

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(512);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor denseBiasAdd0 with size 256 bytes
float* tensor_denseBiasAdd0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor activationRelu0 with size 256 bytes
float* tensor_activationRelu0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 256);

 // Allocating memory for intermediate tensor dense_1Dense with size 128 bytes
float* tensor_dense_1Dense = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 128);

 // Allocating memory for intermediate tensor dense_1Relu0 with size 128 bytes
float* tensor_dense_1Relu0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor dense_2Dense with size 64 bytes
float* tensor_dense_2Dense = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 448);

 // Allocating memory for intermediate tensor dense_2Relu0 with size 64 bytes
float* tensor_dense_2Relu0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 384);

 // Allocating memory for intermediate tensor dense_3BiasAdd0 with size 16 bytes
float* tensor_dense_3BiasAdd0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 368);

 // Allocating memory for intermediate tensor softmaxSoftmax0 with size 16 bytes
float* tensor_softmaxSoftmax0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 352);


Session(std::string filename ="KerasModel.dat") {

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_dense_3bias0, "tensor_dense_3bias0", 2);
   ReadTensorFromStream(f, tensor_dense_3kernel0, "tensor_dense_3kernel0", 16);
   ReadTensorFromStream(f, tensor_dense_2bias0, "tensor_dense_2bias0", 8);
   ReadTensorFromStream(f, tensor_dense_2kernel0, "tensor_dense_2kernel0", 128);
   ReadTensorFromStream(f, tensor_densekernel0, "tensor_densekernel0", 128);
   ReadTensorFromStream(f, tensor_dense_1bias0, "tensor_dense_1bias0", 16);
   ReadTensorFromStream(f, tensor_dense_1kernel0, "tensor_dense_1kernel0", 512);
   ReadTensorFromStream(f, tensor_densebias0, "tensor_densebias0", 32);
   f.close();

}



std::vector<float> infer(float const* tensor_input_1){
   std::vector<float > output_tensor_softmaxSoftmax0(4);
   doInfer(*this, tensor_input_1, output_tensor_softmaxSoftmax0.data() );
   return {output_tensor_softmaxSoftmax0};
}
};   // end of Session


// Input tensor dimensions
using TMVA::Experimental::SOFIE::SingleDim;
using TMVA::Experimental::SOFIE::TensorDims;
using TMVA::Experimental::SOFIE::makeDims;

constexpr std::array<SingleDim, 2> dim_input_1{SingleDim{2}, SingleDim{4}};

constexpr std::array<TensorDims, 1> inputTensorDims{
   makeDims(dim_input_1)
};

constexpr bool hasDynamicInputTensors{false};

inline void doInfer(Session const &session, float const* tensor_input_1, float *tensor_softmaxSoftmax0 ) {

    auto &tensor_activationRelu0 = session.tensor_activationRelu0;
    auto &tensor_denseBiasAdd0 = session.tensor_denseBiasAdd0;
    auto &tensor_dense_1Dense = session.tensor_dense_1Dense;
    auto &tensor_dense_1Relu0 = session.tensor_dense_1Relu0;
    auto &tensor_dense_1bias0 = session.tensor_dense_1bias0;
    auto &tensor_dense_1kernel0 = session.tensor_dense_1kernel0;
    auto &tensor_dense_2Dense = session.tensor_dense_2Dense;
    auto &tensor_dense_2Relu0 = session.tensor_dense_2Relu0;
    auto &tensor_dense_2bias0 = session.tensor_dense_2bias0;
    auto &tensor_dense_2kernel0 = session.tensor_dense_2kernel0;
    auto &tensor_dense_3BiasAdd0 = session.tensor_dense_3BiasAdd0;
    auto &tensor_dense_3bias0 = session.tensor_dense_3bias0;
    auto &tensor_dense_3kernel0 = session.tensor_dense_3kernel0;
    auto &tensor_densebias0 = session.tensor_densebias0;
    auto &tensor_densekernel0 = session.tensor_densekernel0;


//--------- Gemm op_0 { 2 , 4 } * { 4 , 32 } -> { 2 , 32 }
   for (size_t j = 0; j < 2; j++) { 
      size_t y_index = 32 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_denseBiasAdd0 + y_index, tensor_densebias0, 32);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_denseBiasAdd0, false, false, 32, 2, 4, 1, tensor_densekernel0, tensor_input_1, 1,nullptr);

//------ RELU
   for (int id = 0; id < 64 ; id++){
      tensor_activationRelu0[id] = ((tensor_denseBiasAdd0[id] > 0 )? tensor_denseBiasAdd0[id] : 0);
   }

//--------- Gemm op_2 { 2 , 32 } * { 32 , 16 } -> { 2 , 16 }
   for (size_t j = 0; j < 2; j++) { 
      size_t y_index = 16 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_dense_1Dense + y_index, tensor_dense_1bias0, 16);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_dense_1Dense, false, false, 16, 2, 32, 1, tensor_dense_1kernel0, tensor_activationRelu0, 1,nullptr);

//------ RELU
   for (int id = 0; id < 32 ; id++){
      tensor_dense_1Relu0[id] = ((tensor_dense_1Dense[id] > 0 )? tensor_dense_1Dense[id] : 0);
   }

//--------- Gemm op_4 { 2 , 16 } * { 16 , 8 } -> { 2 , 8 }
   for (size_t j = 0; j < 2; j++) { 
      size_t y_index = 8 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_dense_2Dense + y_index, tensor_dense_2bias0, 8);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_dense_2Dense, false, false, 8, 2, 16, 1, tensor_dense_2kernel0, tensor_dense_1Relu0, 1,nullptr);

//------ RELU
   for (int id = 0; id < 16 ; id++){
      tensor_dense_2Relu0[id] = ((tensor_dense_2Dense[id] > 0 )? tensor_dense_2Dense[id] : 0);
   }

//--------- Gemm op_6 { 2 , 8 } * { 8 , 2 } -> { 2 , 2 }
   for (size_t j = 0; j < 2; j++) { 
      size_t y_index = 2 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_dense_3BiasAdd0 + y_index, tensor_dense_3bias0, 2);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_dense_3BiasAdd0, false, false, 2, 2, 8, 1, tensor_dense_3kernel0, tensor_dense_2Relu0, 1,nullptr);

   //------ SOFTMAX - 2  4  1
   for (int i = 0; i < 2; ++i) {
      size_t offset = i * 2;
      float const * x_ptr = &tensor_dense_3BiasAdd0[offset];
      float * y_ptr = &tensor_softmaxSoftmax0[offset];
      float vmax = x_ptr[0];
      for (int j = 1; j < 2; ++j) {
         if (x_ptr[j] > vmax) vmax = x_ptr[j];
      }
      float sum = 0.0;
      for (int j = 0; j < 2; ++j) {
         y_ptr[j] = std::exp(x_ptr[j] - vmax);
         sum += y_ptr[j];
      }
      float inv_sum = 1.0f / sum;
      for (int j = 0; j < 2; ++j) {
         y_ptr[j] *= inv_sum;
      }
   }

}
} //TMVA_SOFIE_KerasModel

#endif  // ROOT_TMVA_SOFIE_KERASMODEL

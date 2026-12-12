//Code generated automatically by TMVA for Inference of Model file [Dyn-Model.onnx] at [Sat Dec 12 22:17:16 2026] 

#ifndef ROOT_TMVA_SOFIE_DYN_MODEL
#define ROOT_TMVA_SOFIE_DYN_MODEL

#include <algorithm>
#include <cmath>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>

namespace TMVA_SOFIE_Dyn_Model{
namespace BLAS{
	extern "C" void sgemv_(const char * trans, const int * m, const int * n, const float * alpha, const float * A,
	                       const int * lda, const float * X, const int * incx, const float * beta, const float * Y, const int * incy);
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS
struct Session;
inline void doInfer(Session const &session, size_t bs,float const* tensor_x, float *tensor_y,float *tensor_h2 );
struct Session {
// initialized (weights and constant) tensors
std::vector<float> fTensor_w2 = std::vector<float>(30);
float * tensor_w2 = fTensor_w2.data();
std::vector<float> fTensor_b2 = std::vector<float>(1);
float * tensor_b2 = fTensor_b2.data();
std::vector<float> fTensor_b1 = std::vector<float>(6);
float * tensor_b1 = fTensor_b1.data();
std::vector<float> fTensor_w1 = std::vector<float>(30);
float * tensor_w1 = fTensor_w1.data();

// --- Positioning intermediate tensor memory --//--- declare the dynamic tensors
float * tensor_y = nullptr;
float * tensor_h4 = nullptr;
float * tensor_h3 = nullptr;
float * tensor_h2 = nullptr;
float * tensor_h1 = nullptr;
//--- dynamic tensors pool
std::vector<char> fDynamicMemoryPool;


size_t fBs;


Session(std::string filename ="Dyn_Model.dat",
        size_t bs = 16) {


   fBs = bs;

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_w2, "tensor_w2", 30);
   ReadTensorFromStream(f, tensor_b2, "tensor_b2", 1);
   ReadTensorFromStream(f, tensor_b1, "tensor_b1", 6);
   ReadTensorFromStream(f, tensor_w1, "tensor_w1", 30);
   f.close();

//  dynamic tensor memory management
   std::vector<TMVA::Experimental::SOFIE::TensorLifeInfo> dynamicTensorInfos;
   dynamicTensorInfos.reserve(5);
   dynamicTensorInfos.push_back( {0, 2, 4* (bs * 6) }); // tensor_h1
   dynamicTensorInfos.push_back( {2, 4, 4* (bs * 5) }); // tensor_h3
   dynamicTensorInfos.push_back( {3, 5, 4* (bs * 5) }); // tensor_h4

   auto memory_result = OrganizeMemory(dynamicTensorInfos);

//  allocating now the memory
   fDynamicMemoryPool = std::vector<char>(memory_result.total_bytes);
   int idx = 0;
   tensor_h1 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_h3 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_h4 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
}



std::vector<std::vector<float>> infer(size_t bs,float const* tensor_x){
   std::vector<float > output_tensor_y(bs * 5);
   std::vector<float > output_tensor_h2(bs * 6);
   if (bs > fBs) {
      throw std::runtime_error("TMVA-SOFIE: dynamic input tensor shape parameter bs exceeds the initialized maximum allowed shape.");
   }
   doInfer(*this, bs,tensor_x, output_tensor_y.data(), output_tensor_h2.data() );
   output_tensor_y.resize(bs * 5);
   output_tensor_h2.resize(bs * 6);
   return {output_tensor_y,output_tensor_h2};
}
};   // end of Session


// Input tensor dimensions
using TMVA::Experimental::SOFIE::SingleDim;
using TMVA::Experimental::SOFIE::TensorDims;
using TMVA::Experimental::SOFIE::makeDims;

constexpr std::array<SingleDim, 2> dim_x{SingleDim{"bs"}, SingleDim{5}};

constexpr std::array<TensorDims, 1> inputTensorDims{
   makeDims(dim_x)
};

constexpr bool hasDynamicInputTensors{true};

inline void doInfer(Session const &session, size_t bs,float const* tensor_x, float *tensor_y,float *tensor_h2 ) {

    auto &tensor_b1 = session.tensor_b1;
    auto &tensor_b2 = session.tensor_b2;
    auto &tensor_h1 = session.tensor_h1;
    auto &tensor_h3 = session.tensor_h3;
    auto &tensor_h4 = session.tensor_h4;
    auto &tensor_w1 = session.tensor_w1;
    auto &tensor_w2 = session.tensor_w2;


//--------- Gemm op_0 { bs , 5 } * { 5 , 6 } -> { bs , 6 }
   for (size_t j = 0; j < bs; j++) { 
      size_t y_index = 6 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_h1 + y_index, tensor_b1, 6);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_h1, false, false, 6, bs, 5, 1, tensor_w1, tensor_x, 1,nullptr);

//------ RELU
   for (int id = 0; id < bs * 6 ; id++){
      tensor_h2[id] = ((tensor_h1[id] > 0 )? tensor_h1[id] : 0);
   }

//--------- Gemm op_2 { bs , 6 } * { 6 , 5 } -> { bs , 5 }
   for (size_t j = 0; j < bs; j++) { 
      size_t y_index = 5 * j;
      TMVA::Experimental::SOFIE::Fill(tensor_h3 + y_index, tensor_b2[0], 5);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_h3, false, false, 5, bs, 6, 0.100000001, tensor_w2, tensor_h2, 1,nullptr);

//------ Sigmoid -- 3
   for (int id = 0; id < bs * 5 ; id++){
      tensor_h4[id] = 1 / (1 + std::exp( - tensor_h3[id]));
   }

   //------ SOFTMAX - 2  bs * 5  1
   for (int i = 0; i < (bs * 5) / (5); ++i) {
      size_t offset = i * 5;
      float const * x_ptr = &tensor_h4[offset];
      float * y_ptr = &tensor_y[offset];
      float vmax = x_ptr[0];
      for (int j = 1; j < 5; ++j) {
         if (x_ptr[j] > vmax) vmax = x_ptr[j];
      }
      float sum = 0.0;
      for (int j = 0; j < 5; ++j) {
         y_ptr[j] = std::exp(x_ptr[j] - vmax);
         sum += y_ptr[j];
      }
      float inv_sum = 1.0f / sum;
      for (int j = 0; j < 5; ++j) {
         y_ptr[j] *= inv_sum;
         y_ptr[j] = std::log(y_ptr[j]);
      }
   }

}
} //TMVA_SOFIE_Dyn_Model

#endif  // ROOT_TMVA_SOFIE_DYN_MODEL

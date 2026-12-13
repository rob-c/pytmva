//Code generated automatically by TMVA for Inference of Model file [Stack.onnx] at [Sat Dec 12 22:17:16 2026] 

#ifndef ROOT_TMVA_SOFIE_STACK
#define ROOT_TMVA_SOFIE_STACK

#include <algorithm>
#include <vector>
#include "TMVA/SOFIE_common.hxx"

namespace TMVA_SOFIE_Stack{
namespace BLAS{
	extern "C" void sgemv_(const char * trans, const int * m, const int * n, const float * alpha, const float * A,
	                       const int * lda, const float * X, const int * incx, const float * beta, const float * Y, const int * incy);
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS
struct Session;
inline void doInfer(Session const &session, float const* tensor_a,float const* tensor_b,float const* tensor_c, float *tensor_p,float *tensor_q );
struct Session {

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(240);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor p with size 120 bytes
float* tensor_p = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor q with size 120 bytes
float* tensor_q = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 120);


Session(std::string = "") {
}



std::vector<std::vector<float>> infer(float const* tensor_a,float const* tensor_b,float const* tensor_c){
   std::vector<float > output_tensor_p(30);
   std::vector<float > output_tensor_q(30);
   doInfer(*this, tensor_a,tensor_b,tensor_c, output_tensor_p.data(), output_tensor_q.data() );
   return {output_tensor_p,output_tensor_q};
}
};   // end of Session


// Input tensor dimensions
using TMVA::Experimental::SOFIE::SingleDim;
using TMVA::Experimental::SOFIE::TensorDims;
using TMVA::Experimental::SOFIE::makeDims;

constexpr std::array<SingleDim, 3> dim_a{SingleDim{3}, SingleDim{2}, SingleDim{4}};
constexpr std::array<SingleDim, 3> dim_b{SingleDim{1}, SingleDim{4}, SingleDim{5}};
constexpr std::array<SingleDim, 3> dim_c{SingleDim{3}, SingleDim{2}, SingleDim{5}};

constexpr std::array<TensorDims, 3> inputTensorDims{
   makeDims(dim_a),
   makeDims(dim_b),
   makeDims(dim_c)
};

constexpr bool hasDynamicInputTensors{false};

inline void doInfer(Session const &session, float const* tensor_a,float const* tensor_b,float const* tensor_c, float *tensor_p,float *tensor_q ) {



//--------- Gemm op_0 { 3 , 2 , 4 } * { 1 , 4 , 5 } -> { 3 , 2 , 5 }
   size_t op_0_y_offset = 0;
   size_t op_0_A_offset = 0;
   for (size_t i = 0; i < 3; i++){
      TMVA::Experimental::SOFIE::Gemm_Call(tensor_p + op_0_y_offset, false, false, 5, 2, 4, 1, tensor_b, tensor_a + op_0_A_offset, 0,nullptr);
      op_0_y_offset += 10;
      op_0_A_offset += 8;
   }

//--------- Gemm op_1 { 3 , 2 , 4 } * { 1 , 4 , 5 } -> { 3 , 2 , 5 }
   size_t op_1_y_offset = 0;
   size_t op_1_A_offset = 0;
   size_t op_1_C_offset = 0;
   for (size_t i = 0; i < 3; i++){
      TMVA::Experimental::SOFIE::Gemm_Call(tensor_q + op_1_y_offset, false, false, 5, 2, 4, 1.5, tensor_b, tensor_a + op_1_A_offset, 0.25,tensor_c + op_1_C_offset);
      op_1_y_offset += 10;
      op_1_A_offset += 8;
      op_1_C_offset += 10;
   }
   //--- applying RELU to output
   TMVA::Experimental::SOFIE::Relu(tensor_q, tensor_q, 30);

}
} //TMVA_SOFIE_Stack

#endif  // ROOT_TMVA_SOFIE_STACK

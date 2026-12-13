//Code generated automatically by TMVA for Inference of Model file [Small.onnx] at [Sat Dec 12 22:17:16 2026] 

#ifndef ROOT_TMVA_SOFIE_SMALL
#define ROOT_TMVA_SOFIE_SMALL

#include <algorithm>
#include <vector>
#include "TMVA/SOFIE_common.hxx"

namespace TMVA_SOFIE_Small{
namespace BLAS{
	extern "C" void sgemv_(const char * trans, const int * m, const int * n, const float * alpha, const float * A,
	                       const int * lda, const float * X, const int * incx, const float * beta, const float * Y, const int * incy);
	extern "C" void sgemm_(const char * transa, const char * transb, const int * m, const int * n, const int * k,
	                       const float * alpha, const float * A, const int * lda, const float * B, const int * ldb,
	                       const float * beta, float * C, const int * ldc);
}//BLAS
struct Session;
inline void doInfer(Session const &session, float const* tensor_x, float *tensor_y );
struct Session {
// initialized (weights and constant) tensors
std::vector<float> fTensor_same = std::vector<float>(200, 1.10000002);
float * tensor_same = fTensor_same.data();
int64_t fTensor_k[3] = { 4, -1, 7};
int64_t * tensor_k = fTensor_k;
int64_t fTensor_shape[3] = { 4, -1, 7};
int64_t * tensor_shape = fTensor_shape;
std::vector<float> fTensor_b = { 2.5};
float * tensor_b = fTensor_b.data();
std::vector<float> fTensor_w = { -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337, 0, -1.33333337, 1, -0.333333343, -1.66666663, 0.666666687, -0.666666687, 1.66666663, 0.333333343, -1, 1.33333337};
float * tensor_w = fTensor_w.data();

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(200);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor y with size 200 bytes
float* tensor_y = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);


Session(std::string = "") {
}



std::vector<float> infer(float const* tensor_x){
   std::vector<float > output_tensor_y(50);
   doInfer(*this, tensor_x, output_tensor_y.data() );
   return {output_tensor_y};
}
};   // end of Session


// Input tensor dimensions
using TMVA::Experimental::SOFIE::SingleDim;
using TMVA::Experimental::SOFIE::TensorDims;
using TMVA::Experimental::SOFIE::makeDims;

constexpr std::array<SingleDim, 2> dim_x{SingleDim{1}, SingleDim{3}};

constexpr std::array<TensorDims, 1> inputTensorDims{
   makeDims(dim_x)
};

constexpr bool hasDynamicInputTensors{false};

inline void doInfer(Session const &session, float const* tensor_x, float *tensor_y ) {

    auto &tensor_b = session.tensor_b;
    auto &tensor_w = session.tensor_w;


//--------- Gemm op_0 { 1 , 3 } * { 3 , 50 } -> { 1 , 50 }
   for (size_t j = 0; j < 1; j++) { 
      size_t y_index = 50 * j;
      TMVA::Experimental::SOFIE::Fill(tensor_y + y_index, tensor_b[j], 50);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_y, false, false, 50, 1, 3, 1, tensor_w, tensor_x, 1,nullptr);

}
} //TMVA_SOFIE_Small

#endif  // ROOT_TMVA_SOFIE_SMALL

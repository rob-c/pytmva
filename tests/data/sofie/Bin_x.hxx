//Code generated automatically by TMVA for Inference of Model file [Bin.onnx] at [Sat Dec 12 22:17:16 2026] 

#ifndef ROOT_TMVA_SOFIE_BIN
#define ROOT_TMVA_SOFIE_BIN

#include <algorithm>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>
#include "TFile.h"

namespace TMVA_SOFIE_Bin{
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
std::vector<float> fTensor_b = std::vector<float>(5);
float * tensor_b = fTensor_b.data();
std::vector<float> fTensor_w = std::vector<float>(15);
float * tensor_w = fTensor_w.data();

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(20);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor y with size 20 bytes
float* tensor_y = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);


Session(std::string filename ="Bin.root") {

//--- reading weights from file
  {
   std::unique_ptr<TFile> rootFile(TFile::Open(filename.c_str(), "READ"));
   if (!rootFile->IsOpen()) {
      throw std::runtime_error("tmva-sofie failed to open ROOT file for input weights");
   }
   if (!rootFile->GetKey("Bin_weights")) {
      throw std::runtime_error("tmva-sofie failed to open ROOT directory for input weights");
   }
  {
      fTensor_b = *reinterpret_cast<std::vector<float>*>(rootFile->Get("Bin_weights/tensor_b"));
  }
  {
      fTensor_w = *reinterpret_cast<std::vector<float>*>(rootFile->Get("Bin_weights/tensor_w"));
  }
  }

}



std::vector<float> infer(float const* tensor_x){
   std::vector<float > output_tensor_y(5);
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


//--------- Gemm op_0 { 1 , 3 } * { 3 , 5 } -> { 1 , 5 }
   for (size_t j = 0; j < 1; j++) { 
      size_t y_index = 5 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_y + y_index, tensor_b, 5);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_y, false, false, 5, 1, 3, 1, tensor_w, tensor_x, 1,nullptr);

}
} //TMVA_SOFIE_Bin

#endif  // ROOT_TMVA_SOFIE_BIN

//Code generated automatically by TMVA for Inference of Model file [same] at [Sat Dec 12 23:38:37 2026] 

#ifndef ROOT_TMVA_SOFIE_SAME
#define ROOT_TMVA_SOFIE_SAME

#include <cmath>
#include <algorithm>
#include <vector>
#include "TMVA/SOFIE_common.hxx"
#include <fstream>

namespace TMVA_SOFIE_same{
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
std::vector<float> fTensor_edge_blocklayer_normoffset0 = std::vector<float>(3);
float * tensor_edge_blocklayer_normoffset0 = fTensor_edge_blocklayer_normoffset0.data();
std::vector<float> fTensor_edge_blockmlplinear_1b0 = std::vector<float>(3);
float * tensor_edge_blockmlplinear_1b0 = fTensor_edge_blockmlplinear_1b0.data();
std::vector<float> fTensor_edge_blockmlplinear_1w0 = std::vector<float>(18);
float * tensor_edge_blockmlplinear_1w0 = fTensor_edge_blockmlplinear_1w0.data();
std::vector<float> fTensor_edge_blocklayer_normscale0 = std::vector<float>(3);
float * tensor_edge_blocklayer_normscale0 = fTensor_edge_blocklayer_normscale0.data();
std::vector<float> fTensor_edge_blockmlplinear_0w0 = std::vector<float>(78);
float * tensor_edge_blockmlplinear_0w0 = fTensor_edge_blockmlplinear_0w0.data();
std::vector<float> fTensor_edge_blockmlplinear_0b0 = std::vector<float>(6);
float * tensor_edge_blockmlplinear_0b0 = fTensor_edge_blockmlplinear_0b0.data();

// --- Positioning intermediate tensor memory --//--- declare the dynamic tensors
float * tensor_edge_updateGemm2 = nullptr;
float * tensor_edge_updateRelu2 = nullptr;
float * tensor_edge_updateRelu0 = nullptr;
float * tensor_edge_updateGemm0 = nullptr;
float * tensor_edge_updateRelu2output = nullptr;
float * tensor_edge_updateInputConcat = nullptr;
//--- dynamic tensors pool
std::vector<char> fDynamicMemoryPool;


size_t fNum_edges;


Session(std::string filename ="same.dat",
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
   ReadTensorFromStream(f, tensor_edge_blocklayer_normoffset0, "tensor_edge_blocklayer_normoffset0", 3);
   ReadTensorFromStream(f, tensor_edge_blockmlplinear_1b0, "tensor_edge_blockmlplinear_1b0", 3);
   ReadTensorFromStream(f, tensor_edge_blockmlplinear_1w0, "tensor_edge_blockmlplinear_1w0", 18);
   ReadTensorFromStream(f, tensor_edge_blocklayer_normscale0, "tensor_edge_blocklayer_normscale0", 3);
   ReadTensorFromStream(f, tensor_edge_blockmlplinear_0w0, "tensor_edge_blockmlplinear_0w0", 78);
   ReadTensorFromStream(f, tensor_edge_blockmlplinear_0b0, "tensor_edge_blockmlplinear_0b0", 6);
   f.close();

//  dynamic tensor memory management
   std::vector<TMVA::Experimental::SOFIE::TensorLifeInfo> dynamicTensorInfos;
   dynamicTensorInfos.reserve(6);
   dynamicTensorInfos.push_back( {0, 2, 4* (num_edges * 13) }); // tensor_edge_updateInputConcat
   dynamicTensorInfos.push_back( {1, 3, 4* (num_edges * 6) }); // tensor_edge_updateGemm0
   dynamicTensorInfos.push_back( {2, 4, 4* (num_edges * 6) }); // tensor_edge_updateRelu0
   dynamicTensorInfos.push_back( {3, 5, 4* (num_edges * 3) }); // tensor_edge_updateGemm2
   dynamicTensorInfos.push_back( {4, 6, 4* (num_edges * 3) }); // tensor_edge_updateRelu2

   auto memory_result = OrganizeMemory(dynamicTensorInfos);

//  allocating now the memory
   fDynamicMemoryPool = std::vector<char>(memory_result.total_bytes);
   int idx = 0;
   tensor_edge_updateInputConcat = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_edge_updateGemm0 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_edge_updateRelu0 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_edge_updateGemm2 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_edge_updateRelu2 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
}



std::vector<float> infer(size_t num_edges,float const* tensor_edge,float const* tensor_receiver,float const* tensor_sender,float const* tensor_global){
   std::vector<float > output_tensor_edge_updateRelu2output(num_edges * 3);
   if (num_edges > fNum_edges) {
      throw std::runtime_error("TMVA-SOFIE: dynamic input tensor shape parameter num_edges exceeds the initialized maximum allowed shape.");
   }
   doInfer(*this, num_edges,tensor_edge,tensor_receiver,tensor_sender,tensor_global, output_tensor_edge_updateRelu2output.data() );
   output_tensor_edge_updateRelu2output.resize(num_edges * 3);
   return {output_tensor_edge_updateRelu2output};
}
inline void doInfer(Session const &session, size_t num_edges,float const* tensor_edge,float const* tensor_receiver,float const* tensor_sender,float const* tensor_global, float *tensor_edge_updateRelu2output ) {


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

//--------- Gemm op_1 { num_edges , 13 } * { 13 , 6 } -> { num_edges , 6 }
   for (size_t j = 0; j < num_edges; j++) { 
      size_t y_index = 6 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_edge_updateGemm0 + y_index, tensor_edge_blockmlplinear_0b0, 6);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_edge_updateGemm0, false, false, 6, num_edges, 13, 1, tensor_edge_blockmlplinear_0w0, tensor_edge_updateInputConcat, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_edges * 6 ; id++){
      tensor_edge_updateRelu0[id] = ((tensor_edge_updateGemm0[id] > 0 )? tensor_edge_updateGemm0[id] : 0);
   }

//--------- Gemm op_3 { num_edges , 6 } * { 6 , 3 } -> { num_edges , 3 }
   for (size_t j = 0; j < num_edges; j++) { 
      size_t y_index = 3 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_edge_updateGemm2 + y_index, tensor_edge_blockmlplinear_1b0, 3);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_edge_updateGemm2, false, false, 3, num_edges, 6, 1, tensor_edge_blockmlplinear_1w0, tensor_edge_updateRelu0, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_edges * 3 ; id++){
      tensor_edge_updateRelu2[id] = ((tensor_edge_updateGemm2[id] > 0 )? tensor_edge_updateGemm2[id] : 0);
   }
//---- Layer Normalization  operator op_5
   // Compute the mean
   for (size_t axis_0 = 0; axis_0 < num_edges; axis_0++) {
      float mean = 0.;
      for (size_t axis_1 = 0; axis_1 < 3; axis_1++) {
         mean += tensor_edge_updateRelu2[axis_0 * 3 + axis_1];
      }
      mean  /= float(3);
   // Compute the inverse Standard Deviation
      float sum = 0.;
      for (size_t axis_1 = 0; axis_1 < 3; axis_1++){
         float tmp = tensor_edge_updateRelu2[axis_0 * 3 + axis_1] - mean;
         sum += tmp*tmp;
      }
      float invStdDev = 1 / std::sqrt(sum / float(3) + 1e-05);
   // Y = Scale o InvStdDev (X - Mean)
      for (size_t axis_1 = 0; axis_1 < 3; axis_1++){
         tensor_edge_updateRelu2output[axis_0 * 3 + axis_1] = tensor_edge_blocklayer_normscale0[axis_1] * invStdDev * (tensor_edge_updateRelu2[axis_0 * 3 + axis_1] - mean) + tensor_edge_blocklayer_normoffset0[axis_1];
      }
   }

}
};
}


namespace Node_Update{
struct Session {

//--------- GNN_Update_Function---node_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_node_blocklayer_normscale0 = std::vector<float>(4);
float * tensor_node_blocklayer_normscale0 = fTensor_node_blocklayer_normscale0.data();
std::vector<float> fTensor_node_blocklayer_normoffset0 = std::vector<float>(4);
float * tensor_node_blocklayer_normoffset0 = fTensor_node_blocklayer_normoffset0.data();
std::vector<float> fTensor_node_blockmlplinear_2w0 = std::vector<float>(24);
float * tensor_node_blockmlplinear_2w0 = fTensor_node_blockmlplinear_2w0.data();
std::vector<float> fTensor_node_blockmlplinear_2b0 = std::vector<float>(4);
float * tensor_node_blockmlplinear_2b0 = fTensor_node_blockmlplinear_2b0.data();
std::vector<float> fTensor_node_blockmlplinear_0w0 = std::vector<float>(54);
float * tensor_node_blockmlplinear_0w0 = fTensor_node_blockmlplinear_0w0.data();
std::vector<float> fTensor_node_blockmlplinear_1w0 = std::vector<float>(36);
float * tensor_node_blockmlplinear_1w0 = fTensor_node_blockmlplinear_1w0.data();
std::vector<float> fTensor_node_blockmlplinear_1b0 = std::vector<float>(6);
float * tensor_node_blockmlplinear_1b0 = fTensor_node_blockmlplinear_1b0.data();
std::vector<float> fTensor_node_blockmlplinear_0b0 = std::vector<float>(6);
float * tensor_node_blockmlplinear_0b0 = fTensor_node_blockmlplinear_0b0.data();

// --- Positioning intermediate tensor memory --//--- declare the dynamic tensors
float * tensor_node_updateRelu3output = nullptr;
float * tensor_node_updateInputConcat = nullptr;
float * tensor_node_updateRelu1 = nullptr;
float * tensor_node_updateGemm1 = nullptr;
float * tensor_node_updateRelu3 = nullptr;
float * tensor_node_updateRelu0 = nullptr;
float * tensor_node_updateGemm3 = nullptr;
float * tensor_node_updateGemm0 = nullptr;
//--- dynamic tensors pool
std::vector<char> fDynamicMemoryPool;


size_t fNum_nodes;


Session(std::string filename ="same.dat",
        size_t num_nodes = 5) {


   fNum_nodes = num_nodes;

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   f.seekg(1503);
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_node_blocklayer_normscale0, "tensor_node_blocklayer_normscale0", 4);
   ReadTensorFromStream(f, tensor_node_blocklayer_normoffset0, "tensor_node_blocklayer_normoffset0", 4);
   ReadTensorFromStream(f, tensor_node_blockmlplinear_2w0, "tensor_node_blockmlplinear_2w0", 24);
   ReadTensorFromStream(f, tensor_node_blockmlplinear_2b0, "tensor_node_blockmlplinear_2b0", 4);
   ReadTensorFromStream(f, tensor_node_blockmlplinear_0w0, "tensor_node_blockmlplinear_0w0", 54);
   ReadTensorFromStream(f, tensor_node_blockmlplinear_1w0, "tensor_node_blockmlplinear_1w0", 36);
   ReadTensorFromStream(f, tensor_node_blockmlplinear_1b0, "tensor_node_blockmlplinear_1b0", 6);
   ReadTensorFromStream(f, tensor_node_blockmlplinear_0b0, "tensor_node_blockmlplinear_0b0", 6);
   f.close();

//  dynamic tensor memory management
   std::vector<TMVA::Experimental::SOFIE::TensorLifeInfo> dynamicTensorInfos;
   dynamicTensorInfos.reserve(8);
   dynamicTensorInfos.push_back( {0, 2, 4* (num_nodes * 9) }); // tensor_node_updateInputConcat
   dynamicTensorInfos.push_back( {1, 3, 4* (num_nodes * 6) }); // tensor_node_updateGemm0
   dynamicTensorInfos.push_back( {2, 4, 4* (num_nodes * 6) }); // tensor_node_updateRelu0
   dynamicTensorInfos.push_back( {3, 5, 4* (num_nodes * 6) }); // tensor_node_updateGemm1
   dynamicTensorInfos.push_back( {4, 6, 4* (num_nodes * 6) }); // tensor_node_updateRelu1
   dynamicTensorInfos.push_back( {5, 7, 4* (num_nodes * 4) }); // tensor_node_updateGemm3
   dynamicTensorInfos.push_back( {6, 8, 4* (num_nodes * 4) }); // tensor_node_updateRelu3

   auto memory_result = OrganizeMemory(dynamicTensorInfos);

//  allocating now the memory
   fDynamicMemoryPool = std::vector<char>(memory_result.total_bytes);
   int idx = 0;
   tensor_node_updateInputConcat = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_node_updateGemm0 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_node_updateRelu0 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_node_updateGemm1 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_node_updateRelu1 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_node_updateGemm3 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
   tensor_node_updateRelu3 = reinterpret_cast<float *>(fDynamicMemoryPool.data() + memory_result.offsets[idx++]);
}



std::vector<float> infer(size_t num_nodes,float const* tensor_edge,float const* tensor_node,float const* tensor_global){
   std::vector<float > output_tensor_node_updateRelu3output(num_nodes * 4);
   if (num_nodes > fNum_nodes) {
      throw std::runtime_error("TMVA-SOFIE: dynamic input tensor shape parameter num_nodes exceeds the initialized maximum allowed shape.");
   }
   doInfer(*this, num_nodes,tensor_edge,tensor_node,tensor_global, output_tensor_node_updateRelu3output.data() );
   output_tensor_node_updateRelu3output.resize(num_nodes * 4);
   return {output_tensor_node_updateRelu3output};
}
inline void doInfer(Session const &session, size_t num_nodes,float const* tensor_edge,float const* tensor_node,float const* tensor_global, float *tensor_node_updateRelu3output ) {


//--------- Concat op_0 --> node_updateInputConcat  { num_nodes , 9 }
   for (size_t i0 = 0; i0 < num_nodes; ++i0) {
         int idxOut = 9*i0;
         int idxIn0 = 3*i0;
         for (size_t iC = 0; iC < 3; ++iC) {
            tensor_node_updateInputConcat[idxOut+iC] = tensor_edge[idxIn0+iC];
         }
         idxOut += 3;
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

//--------- Gemm op_1 { num_nodes , 9 } * { 9 , 6 } -> { num_nodes , 6 }
   for (size_t j = 0; j < num_nodes; j++) { 
      size_t y_index = 6 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_node_updateGemm0 + y_index, tensor_node_blockmlplinear_0b0, 6);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_node_updateGemm0, false, false, 6, num_nodes, 9, 1, tensor_node_blockmlplinear_0w0, tensor_node_updateInputConcat, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_nodes * 6 ; id++){
      tensor_node_updateRelu0[id] = ((tensor_node_updateGemm0[id] > 0 )? tensor_node_updateGemm0[id] : 0);
   }

//--------- Gemm op_3 { num_nodes , 6 } * { 6 , 6 } -> { num_nodes , 6 }
   for (size_t j = 0; j < num_nodes; j++) { 
      size_t y_index = 6 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_node_updateGemm1 + y_index, tensor_node_blockmlplinear_1b0, 6);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_node_updateGemm1, false, false, 6, num_nodes, 6, 1, tensor_node_blockmlplinear_1w0, tensor_node_updateRelu0, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_nodes * 6 ; id++){
      tensor_node_updateRelu1[id] = ((tensor_node_updateGemm1[id] > 0 )? tensor_node_updateGemm1[id] : 0);
   }

//--------- Gemm op_5 { num_nodes , 6 } * { 6 , 4 } -> { num_nodes , 4 }
   for (size_t j = 0; j < num_nodes; j++) { 
      size_t y_index = 4 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_node_updateGemm3 + y_index, tensor_node_blockmlplinear_2b0, 4);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_node_updateGemm3, false, false, 4, num_nodes, 6, 1, tensor_node_blockmlplinear_2w0, tensor_node_updateRelu1, 1,nullptr);

//------ RELU
   for (int id = 0; id < num_nodes * 4 ; id++){
      tensor_node_updateRelu3[id] = ((tensor_node_updateGemm3[id] > 0 )? tensor_node_updateGemm3[id] : 0);
   }
//---- Layer Normalization  operator op_7
   // Compute the mean
   for (size_t axis_0 = 0; axis_0 < num_nodes; axis_0++) {
      float mean = 0.;
      for (size_t axis_1 = 0; axis_1 < 4; axis_1++) {
         mean += tensor_node_updateRelu3[axis_0 * 4 + axis_1];
      }
      mean  /= float(4);
   // Compute the inverse Standard Deviation
      float sum = 0.;
      for (size_t axis_1 = 0; axis_1 < 4; axis_1++){
         float tmp = tensor_node_updateRelu3[axis_0 * 4 + axis_1] - mean;
         sum += tmp*tmp;
      }
      float invStdDev = 1 / std::sqrt(sum / float(4) + 1e-05);
   // Y = Scale o InvStdDev (X - Mean)
      for (size_t axis_1 = 0; axis_1 < 4; axis_1++){
         tensor_node_updateRelu3output[axis_0 * 4 + axis_1] = tensor_node_blocklayer_normscale0[axis_1] * invStdDev * (tensor_node_updateRelu3[axis_0 * 4 + axis_1] - mean) + tensor_node_blocklayer_normoffset0[axis_1];
      }
   }

}
};
}


namespace Global_Update{
struct Session {

//--------- GNN_Update_Function---global_update
// initialized (weights and constant) tensors
std::vector<float> fTensor_global_blockmlplinear_0b0 = std::vector<float>(5);
float * tensor_global_blockmlplinear_0b0 = fTensor_global_blockmlplinear_0b0.data();
std::vector<float> fTensor_global_blocklayer_normoffset0 = std::vector<float>(2);
float * tensor_global_blocklayer_normoffset0 = fTensor_global_blocklayer_normoffset0.data();
std::vector<float> fTensor_global_blockmlplinear_0w0 = std::vector<float>(45);
float * tensor_global_blockmlplinear_0w0 = fTensor_global_blockmlplinear_0w0.data();
std::vector<float> fTensor_global_blockmlplinear_1w0 = std::vector<float>(10);
float * tensor_global_blockmlplinear_1w0 = fTensor_global_blockmlplinear_1w0.data();
std::vector<float> fTensor_global_blocklayer_normscale0 = std::vector<float>(2);
float * tensor_global_blocklayer_normscale0 = fTensor_global_blocklayer_normscale0.data();
std::vector<float> fTensor_global_blockmlplinear_1b0 = std::vector<float>(2);
float * tensor_global_blockmlplinear_1b0 = fTensor_global_blockmlplinear_1b0.data();

//--- Allocating session memory pool to be used for allocating intermediate tensors
std::vector<char> fIntermediateMemoryPool = std::vector<char>(56);


// --- Positioning intermediate tensor memory --
 // Allocating memory for intermediate tensor global_updateInputConcat with size 36 bytes
float* tensor_global_updateInputConcat = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor global_updateGemm0 with size 20 bytes
float* tensor_global_updateGemm0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 36);

 // Allocating memory for intermediate tensor global_updateRelu0 with size 20 bytes
float* tensor_global_updateRelu0 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 16);

 // Allocating memory for intermediate tensor global_updateGemm2 with size 8 bytes
float* tensor_global_updateGemm2 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 8);

 // Allocating memory for intermediate tensor global_updateRelu2 with size 8 bytes
float* tensor_global_updateRelu2 = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 0);

 // Allocating memory for intermediate tensor global_updateRelu2output with size 8 bytes
float* tensor_global_updateRelu2output = reinterpret_cast<float*>(fIntermediateMemoryPool.data() + 48);


Session(std::string filename ="same.dat") {

//--- reading weights from file
   std::ifstream f;
   f.open(filename);
   if (!f.is_open()) {
      throw std::runtime_error("tmva-sofie failed to open file " + filename + " for input weights");
   }
   f.seekg(3359);
   using TMVA::Experimental::SOFIE::ReadTensorFromStream;
   ReadTensorFromStream(f, tensor_global_blockmlplinear_0b0, "tensor_global_blockmlplinear_0b0", 5);
   ReadTensorFromStream(f, tensor_global_blocklayer_normoffset0, "tensor_global_blocklayer_normoffset0", 2);
   ReadTensorFromStream(f, tensor_global_blockmlplinear_0w0, "tensor_global_blockmlplinear_0w0", 45);
   ReadTensorFromStream(f, tensor_global_blockmlplinear_1w0, "tensor_global_blockmlplinear_1w0", 10);
   ReadTensorFromStream(f, tensor_global_blocklayer_normscale0, "tensor_global_blocklayer_normscale0", 2);
   ReadTensorFromStream(f, tensor_global_blockmlplinear_1b0, "tensor_global_blockmlplinear_1b0", 2);
   f.close();

}



std::vector<float> infer(float const* tensor_edge,float const* tensor_node,float const* tensor_global){
   std::vector<float > output_tensor_global_updateRelu2output(2);
   doInfer(*this, tensor_edge,tensor_node,tensor_global, output_tensor_global_updateRelu2output.data() );
   return {output_tensor_global_updateRelu2output};
}
inline void doInfer(Session const &session, float const* tensor_edge,float const* tensor_node,float const* tensor_global, float *tensor_global_updateRelu2output ) {


//--------- Concat op_0 --> global_updateInputConcat  { 1 , 9 }
   TMVA::Experimental::SOFIE::Copy(tensor_global_updateInputConcat, tensor_edge, 3);
   TMVA::Experimental::SOFIE::Copy(tensor_global_updateInputConcat + 3, tensor_node, 4);
   TMVA::Experimental::SOFIE::Copy(tensor_global_updateInputConcat + 3 + 4, tensor_global, 2);

//--------- Gemm op_1 { 1 , 9 } * { 9 , 5 } -> { 1 , 5 }
   for (size_t j = 0; j < 1; j++) { 
      size_t y_index = 5 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_global_updateGemm0 + y_index, tensor_global_blockmlplinear_0b0, 5);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_global_updateGemm0, false, false, 5, 1, 9, 1, tensor_global_blockmlplinear_0w0, tensor_global_updateInputConcat, 1,nullptr);

//------ RELU
   for (int id = 0; id < 5 ; id++){
      tensor_global_updateRelu0[id] = ((tensor_global_updateGemm0[id] > 0 )? tensor_global_updateGemm0[id] : 0);
   }

//--------- Gemm op_3 { 1 , 5 } * { 5 , 2 } -> { 1 , 2 }
   for (size_t j = 0; j < 1; j++) { 
      size_t y_index = 2 * j;
      TMVA::Experimental::SOFIE::Copy(tensor_global_updateGemm2 + y_index, tensor_global_blockmlplinear_1b0, 2);
   }
   TMVA::Experimental::SOFIE::Gemm_Call(tensor_global_updateGemm2, false, false, 2, 1, 5, 1, tensor_global_blockmlplinear_1w0, tensor_global_updateRelu0, 1,nullptr);

//------ RELU
   for (int id = 0; id < 2 ; id++){
      tensor_global_updateRelu2[id] = ((tensor_global_updateGemm2[id] > 0 )? tensor_global_updateGemm2[id] : 0);
   }
//---- Layer Normalization  operator op_5
   // Compute the mean
   for (size_t axis_0 = 0; axis_0 < 1; axis_0++) {
      float mean = 0.;
      for (size_t axis_1 = 0; axis_1 < 2; axis_1++) {
         mean += tensor_global_updateRelu2[axis_0 * 2 + axis_1];
      }
      mean  /= float(2);
   // Compute the inverse Standard Deviation
      float sum = 0.;
      for (size_t axis_1 = 0; axis_1 < 2; axis_1++){
         float tmp = tensor_global_updateRelu2[axis_0 * 2 + axis_1] - mean;
         sum += tmp*tmp;
      }
      float invStdDev = 1 / std::sqrt(sum / float(2) + 1e-05);
   // Y = Scale o InvStdDev (X - Mean)
      for (size_t axis_1 = 0; axis_1 < 2; axis_1++){
         tensor_global_updateRelu2output[axis_0 * 2 + axis_1] = tensor_global_blocklayer_normscale0[axis_1] * invStdDev * (tensor_global_updateRelu2[axis_0 * 2 + axis_1] - mean) + tensor_global_blocklayer_normoffset0[axis_1];
      }
   }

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

std::vector<float> fEdgeUpdates = std::vector<float>(7*3);


std::vector<float> fNodeUpdates = std::vector<float>(5*4);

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

for (size_t k = 0; k < n_edges; k++) { 
   std::copy(fEdgeUpdates.begin()+ k * 3, fEdgeUpdates.begin()+ (k+1) * 3,input_graph.edge_data.GetData() + k * 3);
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
         edgesData.emplace_back(input_graph.edge_data.GetData() + k * 3);
   }
   fNodeAggregateTemp = Aggregate_by_Sum(3,edgesData);
   std::copy(fNodeAggregateTemp.begin(), fNodeAggregateTemp.end(), fNodeEdgeAggregate.begin() + 3 * j);
}

fNodeUpdates = node_update.infer(n_nodes,fNodeEdgeAggregate.data(),fNodeInputs.data(),fGlobInputs.data());

for (size_t k = 0; k < n_nodes; k++) { 
   std::copy(fNodeUpdates.begin()+ k * 4, fNodeUpdates.begin() + (k+1) * 4,input_graph.node_data.GetData() + k * 4);
}

std::vector<float *> allEdgesData; allEdgesData.reserve(n_edges);
for (size_t k = 0; k < n_edges; k++) {
   allEdgesData.emplace_back(input_graph.edge_data.GetData() + k * 3);
}
std::vector<float *> allNodesData; allNodesData.reserve(n_nodes);
for (size_t k = 0; k < n_nodes; k++) {
   allNodesData.emplace_back(input_graph.node_data.GetData() + k * 4);
}

// --- Global Update ---
std::vector<float> Edge_Global_Aggregate = Aggregate_by_Sum(3,allEdgesData);
std::vector<float> Node_Global_Aggregate = Aggregate_by_Sum(4,allNodesData);
std::vector<float> Global_Data = global_update.infer(Edge_Global_Aggregate.data(),Node_Global_Aggregate.data(),input_graph.global_data.GetData());
std::copy(Global_Data.begin(), Global_Data.end(), input_graph.global_data.GetData());
}
};
} //TMVA_SOFIE_same

#endif  // TMVA_SOFIE_ROOT_TMVA_SOFIE_SAME

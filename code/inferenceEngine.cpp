#include "json.hpp"
#include "utils.hpp"
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <regex>
#include <string>
#include <sys/types.h>
#include <unordered_map>
#include <vector>

#define HEADER_SIZE 8
#define NO_HEADS 14
#define NO_LAYERS 24
#define ROPE_THETA 1000000.0f // Qwen2.5 config.json rope_theta

struct weightsInfo {
  std::string dtype;
  std::vector<uint> shape;
  std::vector<uint> data_offsets;
};

void from_json(const nlohmann::json &j, weightsInfo &wegihtInfo) {
  wegihtInfo.dtype = j["dtype"].get<std::string>();
  wegihtInfo.shape = j["shape"].get<std::vector<uint>>();
  wegihtInfo.data_offsets = j["data_offsets"].get<std::vector<uint>>();
};

struct layer {
  uint layerId;
  std::vector<std::vector<float>> input_layernorm_weight;
  std::vector<std::vector<float>> mlp_down_proj_weight;
  std::vector<std::vector<float>> mlp_gate_proj_weight;
  std::vector<std::vector<float>> mlp_up_proj_weight;
  std::vector<std::vector<float>> post_attention_layernorm_weight;
  std::vector<std::vector<float>> self_attn_k_proj_bias;
  std::vector<std::vector<float>> self_attn_k_proj_weight;
  std::vector<std::vector<float>> self_attn_o_proj_weight;
  std::vector<std::vector<float>> self_attn_q_proj_bias;
  std::vector<std::vector<float>> self_attn_q_proj_weight;
  std::vector<std::vector<float>> self_attn_v_proj_bias;
  std::vector<std::vector<float>> self_attn_v_proj_weight;

  void updateEmbeddingsWithAttentions(
      std::vector<std::vector<float>> &tokensEmbeddings) {

    auto normed = tokensEmbeddings;
    rmsNorm(normed, input_layernorm_weight);

    auto queryMatrix =
        matAdd(matMul(normed, matTranspose(self_attn_q_proj_weight)),
               self_attn_q_proj_bias);

    auto keyMatrix =
        matAdd(matMul(normed, matTranspose(self_attn_k_proj_weight)),
               self_attn_k_proj_bias);

    auto valueMatrix =
        matAdd(matMul(normed, matTranspose(self_attn_v_proj_weight)),
               self_attn_v_proj_bias);

    int head_dim = matrixColsCount(queryMatrix) / NO_HEADS;

    applyRope(queryMatrix, head_dim, ROPE_THETA);
    applyRope(keyMatrix, head_dim, ROPE_THETA);

    int no_ks = matrixColsCount(keyMatrix) / head_dim;
    int no_tokens = matrixRowsCount(queryMatrix);
    float inv_sqrt_d = 1.0 / std::sqrt(head_dim);

    auto keyMatrixTransponse = matTranspose(keyMatrix);

    std::vector<std::vector<float>> atten_concat_matrix(
        no_tokens, std::vector<float>(matrixColsCount(queryMatrix)));

    for (int i = 0; i < NO_HEADS; i++) {
      int k_idx = (i * no_ks) / NO_HEADS;
      auto atten_matrix =
          matMul(queryMatrix, i * head_dim, (i + 1) * head_dim,
                 keyMatrixTransponse, k_idx * head_dim, (k_idx + 1) * head_dim);

      for (int x = 0; x < no_tokens; x++) {
        for (int y = 0; y < no_tokens; y++) {
          if (y > x)
            atten_matrix[x][y] = -std::numeric_limits<float>::infinity();
          else
            atten_matrix[x][y] *= inv_sqrt_d;
        }
      }

      softMax(atten_matrix);

      auto atten_values = matMul(atten_matrix, valueMatrix, k_idx * head_dim,
                                 (k_idx + 1) * head_dim);

      for (int x = 0; x < no_tokens; x++) {
        for (int y = 0; y < head_dim; y++) {
          atten_concat_matrix[x][i * head_dim + y] = atten_values[x][y];
        }
      }
    }

    auto output_matrix =
        matMul(atten_concat_matrix, matTranspose(self_attn_o_proj_weight));

    matAdd(tokensEmbeddings, output_matrix);
  }

  void
  updateEmbeddingsWithMLP(std::vector<std::vector<float>> &tokensEmbeddings) {

    auto normed = tokensEmbeddings;
    rmsNorm(normed, post_attention_layernorm_weight);

    auto gate = matMul(normed, matTranspose(mlp_gate_proj_weight));
    auto up = matMul(normed, matTranspose(mlp_up_proj_weight));

    silu(gate);

    size_t rows = gate.size();
    size_t cols = gate[0].size();
    for (size_t i = 0; i < rows; ++i) {
      for (size_t j = 0; j < cols; ++j) {
        gate[i][j] *= up[i][j];
      }
    }

    auto mlp_output = matMul(gate, matTranspose(mlp_down_proj_weight));

    matAdd(tokensEmbeddings, mlp_output);
  }
};

std::vector<std::vector<uint16_t>>
loadWeights(const weightsInfo &li, std::ifstream &fp, uint metadataLen) {

  size_t offsets = li.data_offsets[1] - li.data_offsets[0];
  std::string modelWeights(offsets, '\0');

  fp.clear();
  fp.seekg(metadataLen + li.data_offsets[0]);
  fp.read(modelWeights.data(), offsets);

  uint nrows, ncols;
  if (li.shape.size() == 1) {
    nrows = 1;
    ncols = li.shape[0];
  } else {
    nrows = li.shape[0];
    ncols = li.shape[1];
  }

  std::vector<std::vector<uint16_t>> matrix(nrows,
                                            std::vector<uint16_t>(ncols));

  size_t nbytes = sizeof(uint16_t);

  for (int i = 0; i < nrows; i++) {
    for (int j = 0; j < ncols; j++) {
      std::memcpy(&matrix[i][j],
                  modelWeights.c_str() + i * ncols * nbytes + j * nbytes,
                  nbytes);
    }
  }

  return matrix;
}

struct embedder {
  std::vector<std::vector<uint16_t>> model_embed_tokens_weight;
  std::vector<std::vector<uint16_t>> model_norm_weight;
  std::vector<std::vector<float>>
      model_embed_tokens_f32; // Store converted weights

  std::vector<std::vector<float>> embed(const std::vector<int> &tokens) {
    std::vector<std::vector<float>> tokenEmbeddings;
    for (int token : tokens) {
      if (token >= 0 && token < model_embed_tokens_f32.size()) {
        tokenEmbeddings.push_back(model_embed_tokens_f32[token]);
      } else {
        tokenEmbeddings.push_back(std::vector<float>(896, 0.0f));
      }
    }
    return tokenEmbeddings;
  }

  void finalNorm(std::vector<std::vector<float>> &tokensEmbeddings) {
    rmsNorm(tokensEmbeddings, matbf16Tof32(model_norm_weight));
  };

  int getNewToken(std::vector<std::vector<float>> &tokensEmbeddings) {
    size_t noTokens = tokensEmbeddings.size();

    // Use the pre-converted f32 weights for the LM head
    // We only need the last token's embedding: [1 x 896] * [896 x 151936]

    std::vector<float> lastTokenVector = tokensEmbeddings.back();
    std::vector<float> logits(model_embed_tokens_f32.size(), 0.0f);

    for (size_t v = 0; v < model_embed_tokens_f32.size(); v++) {
      float sum = 0.0f;
      for (size_t d = 0; d < 896; d++) {
        sum += lastTokenVector[d] * model_embed_tokens_f32[v][d];
      }
      logits[v] = sum;
    }

    int maxProbTokenId = 0;
    for (size_t i = 1; i < logits.size(); i++) {
      if (logits[i] > logits[maxProbTokenId])
        maxProbTokenId = i;
    }

    return maxProbTokenId;
  }
};

int main() {

  std::string huggingFaceRoot = "/home/bharadwaja/.cache/huggingface/hub/";
  std::string modelSafeTensors =
      "models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/"
      "7ae557604adf67be50417f59c2c2f167def9a775/model.safetensors";

  std::ifstream tensorsFile(huggingFaceRoot + modelSafeTensors,
                            std::ios::binary);

  if (tensorsFile.is_open()) {
    std::cout << "tensors file openend" << std::endl;
  }

  char headerSizeStr[HEADER_SIZE];
  tensorsFile.read(headerSizeStr, HEADER_SIZE);

  uint64_t headerSize = 0;
  std::memcpy(&headerSize, headerSizeStr, HEADER_SIZE);

  std::cout << "headerSize: " << headerSize << std::endl;

  std::string headers;
  headers.resize(headerSize);
  tensorsFile.read(headers.data(), headerSize);

  std::unordered_map<std::string, weightsInfo> weightsMetaData;

  auto start = std::chrono::system_clock::now();
  nlohmann::json root = nlohmann::json::parse(headers);
  for (const auto &[key, value] : root.items()) {
    if (key == "__metadata__")
      continue;

    weightsMetaData[key] = value.get<weightsInfo>();
  }
  auto end = std::chrono::system_clock::now();

  printf("deser and loaded headers. size: %ld and time taken: %ld\n",
         weightsMetaData.size(),
         std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
             .count());

  start = std::chrono::system_clock::now();
  std::unordered_map<uint, layer> layersMap;

  embedder emb;
  for (const auto &[key, li] : weightsMetaData) {

    if (key == "model.embed_tokens.weight") {
      emb.model_embed_tokens_weight =
          loadWeights(li, tensorsFile, HEADER_SIZE + headerSize);
      emb.model_embed_tokens_f32 = matbf16Tof32(emb.model_embed_tokens_weight);
      continue;
    }

    if (key == "model.norm.weight") {
      emb.model_norm_weight =
          loadWeights(li, tensorsFile, HEADER_SIZE + headerSize);
      continue;
    }

    std::regex layerIdRe("model.layers.(\\d*).*");
    std::smatch layerIdSmatch;

    if (!std::regex_search(key, layerIdSmatch, layerIdRe)) {
      std::cout << "Fail key: " << key << std::endl;
      continue;
    }

    uint layerId = std::stoul(layerIdSmatch[1]);
    layer &l = layersMap[layerId];
    l.layerId = layerId;

    if (std::regex_search(key, std::regex("input_layernorm.weight")))
      l.input_layernorm_weight =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("mlp.down_proj.weight")))
      l.mlp_down_proj_weight =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("mlp.gate_proj.weight")))
      l.mlp_gate_proj_weight =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("mlp.up_proj.weight")))
      l.mlp_up_proj_weight =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("post_attention_layernorm.weight")))
      l.post_attention_layernorm_weight =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("self_attn.k_proj.bias")))
      l.self_attn_k_proj_bias =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("self_attn.k_proj.weight")))
      l.self_attn_k_proj_weight =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("self_attn.o_proj.weight")))
      l.self_attn_o_proj_weight =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("self_attn.q_proj.bias")))
      l.self_attn_q_proj_bias =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("self_attn.q_proj.weight")))
      l.self_attn_q_proj_weight =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("self_attn.v_proj.bias")))
      l.self_attn_v_proj_bias =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
    if (std::regex_search(key, std::regex("self_attn.v_proj.weight")))
      l.self_attn_v_proj_weight =
          matbf16Tof32(loadWeights(li, tensorsFile, HEADER_SIZE + headerSize));
  }

  end = std::chrono::system_clock::now();

  printf("loaded model weights. size: %ld and time taken: %ld\n",
         layersMap.size(),
         std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
             .count());

  tensorsFile.close();

  printf("Starting inference engine...\n");

  std::vector<float> inputTokens;
  while (true) {
    printf("Enter Next N Words to be generated");
    int n_words;
    std::cin >> n_words;

    std::string tokenString;
    printf("\nEnter token IDs (space separated, e.g., '15496 11 255') or "
           "'exit' to quit: ");

    if (!std::getline(std::cin >> std::ws, tokenString) ||
        tokenString == "exit") {
      break;
    }


    // 1. Parse the string input into a vector of token IDs (integers)
    std::vector<int> inputTokens;
    std::stringstream ss(tokenString);
    int tempToken;
    while (ss >> tempToken) {
      inputTokens.push_back(tempToken);
    }

    if (inputTokens.empty()) {
      printf("No valid tokens entered.\n");
      continue;
    }

    auto start = std::chrono::system_clock::now();
    for (int words = 0; words < n_words; words++) {

      // 2. Get embeddings from the embedder (now returns float)
      std::vector<std::vector<float>> tokensEmbeddings = emb.embed(inputTokens);

      // 3. Pass through the Transformer Layers in strict order
      for (uint i = 0; i < NO_LAYERS; ++i) {
        layer &l = layersMap[i];
        l.updateEmbeddingsWithAttentions(tokensEmbeddings);
        l.updateEmbeddingsWithMLP(tokensEmbeddings);
      }

      emb.finalNorm(tokensEmbeddings);
      int newToken = emb.getNewToken(tokensEmbeddings);

      inputTokens.push_back(newToken);
    }

    auto end = std::chrono::system_clock::now();
    printf("Time taken to complete inference for this input: "
           "%ld ms\n",
           std::chrono::duration_cast<std::chrono::milliseconds>(end - start)
               .count());

    print_int_vec(inputTokens);
  }
}

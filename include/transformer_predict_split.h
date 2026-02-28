#include "transformer.h"
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef PARALLEL
#ifndef TPSPLIT
#define TPSPLIT 1

extern size_t CHUNK_LEN;

// ========================================================================================================================================
//  .o88b.  .d88b.  .88b  d88. d8888b. db    db d888888b d88888b      d88888b db    db d8b   db  .o88b. d888888b d888888b  .d88b.  d8b   db             
// d8P  Y8 .8P  Y8. 88'YbdP`88 88  `8D 88    88 `~~88~~' 88'          88'     88    88 888o  88 d8P  Y8 `~~88~~'   `88'   .8P  Y8. 888o  88             
// 8P      88    88 88  88  88 88oodD' 88    88    88    88ooooo      88ooo   88    88 88V8o 88 8P         88       88    88    88 88V8o 88             
// 8b      88    88 88  88  88 88~~~   88    88    88    88~~~~~      88~~~   88    88 88 V8o88 8b         88       88    88    88 88 V8o88             
// Y8b  d8 `8b  d8' 88  88  88 88      88b  d88    88    88.          88      88b  d88 88  V888 Y8b  d8    88      .88.   `8b  d8' 88  V888             
//  `Y88P'  `Y88P'  YP  YP  YP 88      ~Y8888P'    YP    Y88888P      YP      ~Y8888P' VP   V8P  `Y88P'    YP    Y888888P  `Y88P'  VP   V8P               
// ========================================================================================================================================

/**
 * @brief Replace the call for each sub function: {calcul_mha_q,calcul_k_cache,calcul_v_cache}.
 * This create only one pragma omp parallel and has nowait to allow for theorical less function call, and more 
 * concurrent work.
 */
void calcul_qkv_merged(
    // Dimensions communes
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t embedding_dim,
    size_t context_len,
    size_t cached_count,
    float mha_norm[restrict CHUNK_LEN][embedding_dim],
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count][CHUNK_LEN][head_dim],
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float v_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    uint16_t mha_q_weight[restrict layer_count][kv_head_count][q_head_per_kv_head_count][head_dim][embedding_dim],
    uint16_t mha_k_weight[restrict layer_count][kv_head_count][head_dim][embedding_dim],
    uint16_t mha_v_weight[restrict layer_count][kv_head_count][head_dim][embedding_dim]
);

           
void init_embedding(
    int* token,
    size_t embedding_dim,
    size_t token_count,
    size_t vocabulary_len,
    float embedding[restrict CHUNK_LEN][embedding_dim],
    uint16_t embedding_weight[restrict vocabulary_len][embedding_dim]
);

void fin_chunk(
    size_t token_count,
    size_t embedding_dim,
    size_t epsilon,
    size_t logits_count,
    size_t vocabulary_len,
    float embedding[restrict CHUNK_LEN][embedding_dim],
    uint16_t out_norm_weight[restrict embedding_dim],
    uint16_t out_weight[restrict vocabulary_len][embedding_dim],
    float logits[restrict CHUNK_LEN][vocabulary_len]
);
void rmsnorm(
    size_t sequence_len,
    size_t embedding_dim,
    float y[sequence_len][embedding_dim],
    float x[sequence_len][embedding_dim],
    uint16_t w[embedding_dim],
    float epsilon
);
void calcul_mha_q(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t embedding_dim,
    float mha_norm[restrict CHUNK_LEN][embedding_dim],
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count]
               [CHUNK_LEN][head_dim],
    uint16_t mha_q_weight[restrict layer_count][kv_head_count]
                         [q_head_per_kv_head_count][head_dim][embedding_dim]
);

void calcul_k_cache(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    size_t embedding_dim,
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float mha_norm[restrict CHUNK_LEN][embedding_dim],
    uint16_t mha_k_weight[restrict layer_count][kv_head_count][head_dim]
                         [embedding_dim]
);

void calcul_v_cache(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    size_t embedding_dim,
    float v_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float mha_norm[restrict CHUNK_LEN][embedding_dim],
    uint16_t mha_v_weight[restrict layer_count][kv_head_count][head_dim]
                         [embedding_dim]
);

void calcul_ropeq_mha_q_rope_K_merged(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count]
    [CHUNK_LEN][head_dim],
    float rope_cos_sin[restrict context_len][head_dim],
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim]
);

void calcul_ropeq_mha_q(
    size_t kv_head_count,
    size_t context_len,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count]
               [CHUNK_LEN][head_dim],
    float rope_cos_sin[restrict context_len][head_dim]
);

void calcul_rope_K(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim],

    float rope_cos_sin[restrict context_len][head_dim]
);

void calcul_multihead_attention(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t context_len,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t head_dim,
    size_t cached_count,
    float mha_score[restrict kv_head_count][q_head_per_kv_head_count]
                   [CHUNK_LEN][context_len],
    float mha_q[restrict kv_head_count][q_head_per_kv_head_count]
               [CHUNK_LEN][head_dim],
    float k_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float v_cache[restrict layer_count][kv_head_count][context_len][head_dim],
    float mha_att[restrict CHUNK_LEN][kv_head_count]
                 [q_head_per_kv_head_count][head_dim]
);

void calcul_mha_out(
    size_t l,
    size_t layer_count,
    size_t kv_head_count,
    size_t q_head_per_kv_head_count,
    size_t token_count,
    size_t embedding_dim,
    size_t q_head_count,
    size_t head_dim,
    float mha_out[restrict CHUNK_LEN][embedding_dim],
    uint16_t mha_out_weight[restrict layer_count][embedding_dim]
                           [q_head_count * head_dim],
    float mha_att[restrict CHUNK_LEN][kv_head_count]
                 [q_head_per_kv_head_count][head_dim]
);

void calcul_residual_connection(
    size_t token_count,
    size_t embedding_dim,
    float embedding[restrict CHUNK_LEN][embedding_dim],
    float mha_out[restrict CHUNK_LEN][embedding_dim]
);

void calcul_ffnc(
    size_t l,
    size_t layer_count,
    size_t token_count,
    size_t hidden_dim,
    size_t embedding_dim,
    float ffn_norm[restrict CHUNK_LEN][embedding_dim],
    float ffn_fc[restrict CHUNK_LEN][hidden_dim],
    uint16_t ffn_fc_weight[restrict layer_count][hidden_dim][embedding_dim]

);

void calcul_ffup(
    size_t l,
    size_t layer_count,
    size_t token_count,
    size_t hidden_dim,
    size_t embedding_dim,
    float ffn_up[restrict CHUNK_LEN][hidden_dim],
    float ffn_norm[restrict CHUNK_LEN][embedding_dim],
    uint16_t ffn_up_weight[restrict layer_count][hidden_dim][embedding_dim]
);

void calcul_swiglu(
    size_t l,
    size_t layer_count,
    size_t token_count,
    size_t hidden_dim,
    size_t embedding_dim,
    float ffn_out[restrict CHUNK_LEN][embedding_dim],
    float ffn_fc[restrict CHUNK_LEN][hidden_dim],
    float ffn_up[restrict CHUNK_LEN][hidden_dim],
    uint16_t ffn_out_weight[restrict layer_count][embedding_dim][hidden_dim],
    float embedding[restrict CHUNK_LEN][embedding_dim]
);

void calcul_ff_up_nc_solo_processus(
    size_t l,
    size_t layer_count,
    size_t token_count,
    size_t hidden_dim,
    size_t embedding_dim,
    float ffn_up[restrict CHUNK_LEN][hidden_dim],
    float ffn_norm[restrict CHUNK_LEN][embedding_dim],
    uint16_t ffn_up_weight[restrict layer_count][hidden_dim][embedding_dim],
    float ffn_fc[restrict CHUNK_LEN][hidden_dim],
    uint16_t ffn_fc_weight[restrict layer_count][hidden_dim][embedding_dim]
);

void calcul_ff_up_nc(
    size_t l,
    size_t layer_count,
    size_t token_count,
    size_t hidden_dim,
    size_t embedding_dim,
    float ffn_up[restrict CHUNK_LEN][hidden_dim],
    float ffn_norm[restrict CHUNK_LEN][embedding_dim],
    uint16_t ffn_up_weight[restrict layer_count][hidden_dim][embedding_dim],
    float ffn_fc[restrict CHUNK_LEN][hidden_dim],
    uint16_t ffn_fc_weight[restrict layer_count][hidden_dim][embedding_dim]
);

// ========================================================================================================================================
// ========================================================================================================================================



#include "mpi_aligner.h"


/**
 * @brief Host for N process N*2 MPI_COMM where the MPI_COMM_WORLD has been split 
 *  into 2 worlds center around the process i
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
extern MPIC_split * MPI_COMM_SUBWORLD;


/**
 * @brief VECTORS TYPE FOR CUSTOMS GATHER SPECIFIC TO A WORK SECTION
 * 
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
extern MPIT_vector vectors_ff_fulllength[2];
extern MPIT_vector vectors_ff[2];



/**
  * @brief Master function to call to create all needed structure for work sharing inside layers.
  * 
  * @param token_count 
  * @param hidden_dim 
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
  */
void init_share_structures(size_t token_count, size_t hidden_dim);



/**
 * @brief Free structure initialized by init_share_structures
 * 
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
void free_share_structures();

/**
 * @brief Create vectors and worlds for the feedforward calculations because they are work intensive.
 *  They be computed parallel to each other se we split the world into 2 and make process split the work.
 *  This wiil lead to an array of token_count being partially written by each process, ehence the need for
 *  custom vector with empty space that will be written and interlace.
 * 
 * @param token_count 
 * @param hidden_dim 
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
void __ff_up_nc_split_and_vectors(size_t token_count, size_t hidden_dim);
void __FREE_ff_up_nc_split_and_vectors();

#endif
#endif
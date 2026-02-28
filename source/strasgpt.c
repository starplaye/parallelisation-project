#include "options.h"
#include "safetensors.h"
#include "sampler.h"
#include "tokenizer.h"
#include "transformer.h"
#include "util.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "mpi_aligner.h"

#include "csv.h"

#define _GNU_SOURCE
#include <sys/resource.h>

#ifdef PARALLEL
#ifdef SHARE_LAYER_WORK
#include "transformer_predict_split.h"
#endif
#include <omp.h>
#include <mpi.h>
#else
#define MPI_SUCCESS            0
#define MPI_COMM_WORLD         0
#define omp_get_thread_num()   0
#define omp_get_num_threads()  1
#define omp_set_num_threads(a)
#define MPI_Init(a, b)         MPI_SUCCESS
#define MPI_Comm_rank(a, b)    (*(b) = 0, MPI_SUCCESS)
#define MPI_Comm_size(a, b)    (*(b) = 1, MPI_SUCCESS)
#define MPI_Finalize()         MPI_SUCCESS
#endif

#define TAG_STOP 0x02A

extern long TTH;
extern long qmatmult;
extern long kmatmul;
extern long vmatmul;
extern long ropeq;
extern long ropek;
extern long allqhead;
extern long finalmatmul;
extern long residual;
extern long ffnfc;
extern long ffnup;
extern long swiglu;
extern long ffnout;
extern long resconnection;
extern long classifierlogits;

extern int json_scanner_lex_destroy(void);

// Global variables for MPI rank/size we may declare extern in other files
int mpi_rank, mpi_size;

int VERBOSE_LOGGING = 0;
size_t CHUNK_LEN;

extern unsigned long long total_more, total_zero;

// Return time in milliseconds, for benchmarking the model speed
static long time_in_ms(void) {
  struct timespec time;
  clock_gettime(CLOCK_REALTIME, &time);
  return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

// Return peak memory usage of the process in GB
static double peak_rss_gb(void) {
  struct rusage ru;
  if (getrusage(RUSAGE_SELF, &ru) != 0) {
    return -1.0;
  }

#if defined(__APPLE__) && defined(__MACH__)
  // macOS: ru_maxrss is in bytes
  return (double)ru.ru_maxrss / (1024.0 * 1024.0 * 1024.0);
#else
  // Linux: ru_maxrss is in kilobytes
  return (double)ru.ru_maxrss / (1024.0 * 1024.0);
#endif
}

int main(int argc, char* argv[]) {
  long time_main_start = time_in_ms();
  // Prepare all the components needed for text generation:
  // - Options from command line arguments
  options_t* options = options_read(argc, argv);
  VERBOSE_LOGGING = options->verbose;
  CHUNK_LEN = options->CHUNK_LEN;
  if(CHUNK_LEN == 0)
    CHUNK_LEN = TRANSFORMER_CHUNK_MAX_LEN;
  // options_print(stderr, options);

  // Let all processes and threads print their IDs
  if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
    UTIL_DIE("MPI_Init failed");
  }
  if (MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank) != MPI_SUCCESS) {
    UTIL_DIE("MPI_Comm_rank failed");
  }
  if (MPI_Comm_size(MPI_COMM_WORLD, &mpi_size) != MPI_SUCCESS) {
    UTIL_DIE("MPI_Comm_size failed");
  }

  if(mpi_rank == 0)
  fprintf(stderr, "\n");

  // Set OpenMP parameters
  setenv("OMP_WAIT_POLICY", "ACTIVE", 1);
  omp_set_num_threads(options->thread_count);

  #pragma omp parallel
  {
    fprintf(
      stderr,
      "StrasGPT OpenMP thread %2d (total %2d) of MPI rank %2d (total %2d)\n",
      omp_get_thread_num(),
      omp_get_num_threads(),
      mpi_rank,
      mpi_size
    );
  }
  
  if (mpi_rank == 0) {
    fprintf(stderr, "\n");
  }

  // - Safetensors model files
  safetensors_t* safetensors = safetensors_read(options);
  if (options->show_safetensors) {
    safetensors_print(stderr, safetensors);
    safetensors_free(safetensors);
    options_free(options);
    return EXIT_SUCCESS;
  }

  if (options->show_model) {
    safetensors_print_model_infos(stderr, safetensors);
    safetensors_free(safetensors);
    options_free(options);
    return EXIT_SUCCESS;
  }
  #ifdef PARALLEL
  #ifdef OMP_V2
  set_layers_split(mpi_size,safetensors->layer_count);
  #elif OMP_V4
  create_cluster(options->cluster_size, safetensors->layer_count, safetensors->kv_head_count);
  #endif
  #endif
  // - Tokenizer (ugly getting EOS/BOS from safetensors at the moment)
  tokenizer_t* tokenizer = tokenizer_read(options);
  tokenizer->bos_token_id = safetensors->bos_token_id;
  tokenizer->eos_token_id = safetensors->eos_token_id;
  if(mpi_rank == 0){
    #ifdef PARALLEL
    #ifdef OMP_V2
    print_layers_split(mpi_size);
    #endif
    #endif
    tokenizer_print(stderr, tokenizer);
    fprintf(stderr, "\n");
  }

  // - Transformer model from safetensors
  transformer_t* transformer = transformer_from_safetensors(safetensors);
  if(mpi_rank == 0){
    transformer_print(stderr, transformer);
    fprintf(stderr, "\n");
  }

  // - Sampler for next-token selection
  sampler_t* sampler = sampler_build(options, transformer);
  if(mpi_rank == 0){
    sampler_print(stderr, sampler);
    fprintf(stderr, "\n");
  }

  // Get the prompt, either from file or command line argument
  char* prompt = NULL;
  char* file_prompt = NULL;
  if (options->use_prompt_file) {
    FILE* pf = fopen(options->prompt_file, "rb");
    if (!pf) {
      UTIL_ERROR("can't open prompt file");
    }
    fseek(pf, 0, SEEK_END);
    long fsize = ftell(pf);
    fseek(pf, 0, SEEK_SET);
    file_prompt = malloc(fsize + 1);
    if (!file_prompt) {
      UTIL_DIE("malloc failed for file_prompt");
    }
    size_t read_count = fread(file_prompt, 1, fsize, pf);
    if (read_count != (size_t)fsize) {
      UTIL_ERROR("failed to read the entire prompt file");
    }
    fclose(pf);
    file_prompt[fsize] = '\0';
    // Strip trailing newline if present
    if (fsize > 0 && file_prompt[fsize - 1] == '\n') {
      file_prompt[fsize - 1] = '\0';
    }
    prompt = file_prompt;
  } else {
    prompt = options->prompt_string;
  }

  // Tokenize the prompt into token sequence
  size_t token_count = 0;
  int* token = NULL;
  tokenizer_tokenize(tokenizer, prompt, true, false, &token_count, &token);
  time_main_start = time_in_ms() - time_main_start;
  if (token_count < 1) {
    UTIL_ERROR("expected at least 1 prompt token");
  }
  if(mpi_rank == 0){

    tokenizer_print_tokens(tokenizer, stderr, token_count, token, 4);
    fprintf(stderr, "\n");
    // Print the prompt string (in blue)
    fprintf(stderr, "\033[1;34m");
    while (*prompt) {
      fprintf(stderr, "%c", *prompt);
      prompt++;
    }
    fprintf(stderr, "\033[0m");
  }

  // Prepare timing
  long start = 0;
  long end = 0;
  double prefill_time = 0.0;
  double decode_time = 0.0;

  // Prepare to get prediction results
  size_t generated_count = 0; // Number of tokens generated so far
  size_t vocabulary_len = 0; // Will be filled by transformer_logits_malloc
  float* logits = transformer_logits_malloc(transformer, 1, &vocabulary_len);
  #ifdef SHARE_LAYER_WORK
  init_share_structures(token_count,transformer->config->hidden_dim);
  #endif

  // First achieve prompt processing (prefill):
  // - Get the logits (probability distribution) for the next token
  start = time_in_ms();
  transformer_predict(transformer, token_count, token, 1, logits);
  end = time_in_ms();
  prefill_time = (end - start) / 1000.0;
  
  // - Select the next token from the logits
  int predicted_token;
  if (mpi_rank == 0) {
    predicted_token = sampler_sample(sampler, logits);
  }
  #ifdef PARALLEL
  // Tableau de requêtes pour envoyer le signal à tous les esclaves sans bloquer
  MPI_Request* stop_requests = NULL; 
  if (mpi_rank == 0 && mpi_size > 1) {
      stop_requests = malloc(sizeof(MPI_Request) * (mpi_size - 1));
  }
  #endif
  // - Decode the token into a string
  char* predicted_string = tokenizer_decode(tokenizer, predicted_token);
  // - Print the token string
  if(mpi_rank == 0)
  tokenizer_print_token_string(stdout, predicted_string);
  generated_count++;
  int token_to_use = 1;
  // omp_set_num_threads(1);
  // Then achieve token generation (decode), one by one
<<<<<<< HEAD
  #define DECODE_BATCH 2
=======
  while (generated_count < options->step_count) {
    start = time_in_ms();
    transformer_predict(transformer, token_to_use , &predicted_token, 1, logits);
    end = time_in_ms();
    decode_time += (end - start) / 1000.0;
>>>>>>> 4c8f013 (stable result and 300 tks/s)

  while (generated_count < options->step_count) {
      int tokens[DECODE_BATCH];
      int n = 0;

    //   #pragma omp parallel
    //   #pragma omp single
    //   {

    //   #pragma omp
      for (int i = 0; i < DECODE_BATCH && generated_count < options->step_count; i++) {
          start = time_in_ms();
          transformer_predict(transformer, token_to_use, &predicted_token, 1, logits);
          end = time_in_ms();
          decode_time += (end - start) / 1000.0;

          if (mpi_rank == 0) {
              predicted_token = sampler_sample(sampler, logits);
          }

        //   #ifdef PARALLEL
        //   MPI_Bcast(&predicted_token, 1, MPI_INT, 0, MPI_COMM_WORLD);
        //   #endif
          tokens[n] = predicted_token;
          generated_count++;
          n++;
          if (predicted_token == tokenizer->eos_token_id)
              break;
      }


      for (int i = 0; i < n; i++) {
          if (tokens[i] != tokenizer->eos_token_id) {
              predicted_string = tokenizer_decode(tokenizer, tokens[i]);
              if (mpi_rank == 0)
                  tokenizer_print_token_string(stdout, predicted_string);
          } else {
              if (mpi_rank == 0)
                  fprintf(stdout, "%s", TOKENIZER_STRING_TOKEN_EOS);
              #ifdef PARALLEL
              int stop_msg = 1;
              for (int r = 1; r < mpi_size; r++) {
                  MPI_Isend(&stop_msg, 1, MPI_INT, r, TAG_STOP, MPI_COMM_WORLD, &stop_requests[r-1]);
              }
              #endif
              generated_count = options->step_count;
              break;
          }
      }
    //   }
  }
  double peak_gb_usage = peak_rss_gb();
  double maxtotal = peak_gb_usage;
  #ifdef PARALLEL
  if (mpi_rank == 0 && mpi_size > 1) free(stop_requests);
  MPI_Reduce(&peak_gb_usage, &maxtotal, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  #endif
  if(mpi_rank == 0)
  {

    printf("\n");
    
    // Report maximum memory usage by the process
    fprintf(stderr, "\nMax memory used (RSS): %.2f GB | %.2f Gb accross all process", peak_gb_usage,maxtotal);
    
    // Report achieved tok/s
    fprintf(
      stderr,
      "\nPrompt processing (prefill): %4zu tokens in %7.3f s (%f token/s)\n",
      token_count,
      prefill_time,
      token_count / prefill_time
    );
  }
  if (generated_count >= 1 && mpi_rank == 0) {
    fprintf(
        stderr,
        "Token generation  (decode):  %4zu tokens in %7.3f s (%f token/s)\n",
        (generated_count - 1),
        decode_time,
        (generated_count - 1) / decode_time
    );
    printf("qmatmult:%ld - kmatmul:%ld - vmatmul:%ld - ropeq:%ld\n - ropek:%ld - allqhead:%ld - finalmatmul:%ld - residual:%ld\n - ffnfc:%ld - ffnup:%ld - swiglu:%ld - ffnout:%ld\n - resconnection:%ld - classifierlogits:%ld\n",
      qmatmult,
      kmatmul,
      vmatmul,
      ropeq,
      ropek,
      allqhead,
      finalmatmul,
      residual,
      ffnfc,
      ffnup,
      swiglu,
      ffnout,
      resconnection,
      classifierlogits);
  }
  if(mpi_rank == 0){

    printf("Time too from main to start tokenize : %2.3lf.s \n", ((double)time_main_start/1000));
    
    append_to_csv(options->thread_count, token_count, generated_count, prefill_time, decode_time, "./ana/omp.csv");
  }

  // Cleanup
  if (options->use_prompt_file) {
    free(file_prompt);
  }
  safetensors_free(safetensors);
  tokenizer_free(tokenizer);
  transformer_free(transformer);
  sampler_free(sampler);
  options_free(options);
  free(logits);
  free(token);
  json_scanner_lex_destroy();

  #ifdef SHARE_LAYER_WORK
  free_share_structures();
  #endif

  if (MPI_Finalize() != MPI_SUCCESS) {
    UTIL_DIE("MPI_Finalize failed");
  }
  return EXIT_SUCCESS;
}

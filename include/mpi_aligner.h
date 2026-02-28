#include <stdlib.h>

#ifndef MPI_ALIGNER_H
#define MPI_ALIGNER_H 1
#ifdef PARALLEL
#include <mpi.h>


extern int localClusterID;
extern int total_cluster;
extern int cluster_rank;
extern int cluster_size;
extern int cowners_rank;
extern int cowners_size;
extern MPI_Comm localCluster;
extern MPI_Comm clusterHeads;


#define LAYER_PRELOAD_LIMIT 2

/**
 * @brief Define the [lower,upper[ limits of layers to compute
 * 
 */
typedef struct {
    int start;
    int end;
} layer_limit_t;

extern long TTH;

/**
 * @brief Define a double vector type for a specifics
 * alignement with both a short and long version to be used based on token_count
 * (Long for prompt processing => CHUNK_LEN)
 * (Short for decode => 1) 
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
typedef struct {
    MPI_Datatype vshort;
    MPI_Datatype vlong;
    MPI_Datatype unit_type;
    size_t blocklen_long;
    size_t blocklen_short;
} MPIT_vector;

/**
 * @brief Structure containing both side of a scatterv_splitwork,
 * host should be in both.
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
typedef struct{
    MPI_Comm fh_world;
    MPI_Comm sh_world;
} MPIC_split;

/**
 * @brief Structure containing the result and partition information of a Scatterv_overhead.
 *
 * This structure holds all necessary parameters to define how data was split
 * across processes, especially when handling non-divisible total counts (overhead).
 *
 * @param base_count The base amount of data assigned to a short process (T / N, integer division).
 * @param count the actual amount of data assigned to the current process (base_count or base_count + 1).
 * @param n_long the number of long processes (processes receiving base_count + 1).
 * @param n_short the number of short processes (processes receiving base_count).
 * @param bloc_size the size in bytes of a unit.
 * @param types structure containing the vectors types used for the operation.
 * @param comms structure containing the MPI communicators used for this operation (if the world was split, e.g., in Scatterv_splitwork).
 * @param color the color used for the MPI_Comm_split operation that may have created comms.
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
typedef struct {
    size_t base_count;
    size_t count;
    int n_long;
    int n_short;
    size_t bloc_size;
    MPIT_vector types;
    MPIC_split comms;
    int color;
  } svo_result;

// Array containing the layer limits for each MPI process
extern layer_limit_t * layers_split;


// Maximum hosting layers count 
// The maximum number of layers assigned to a single MPI process
// In theory either the same for all or the last process has more.
extern int max_HLC;

/**
 * @brief Split the layers for the tensors into different MPI processes
 * 
 * @param np 
 * @param layers 
 */
void set_layers_split(int np, int layers);

/**
 * @brief Get the mpi process owning the layer l
 * For the v4 using cluster, it actually return the cluster ID.
 * 
 * @param l 
 * @return int 
 */
int get_root(int l);


/**
 * @brief Print the layer split (start - end) informations up to the np-th process.
 * 
 * @param np 
 */
void print_layers_split(int np);    



/**
 * @brief Create the two vector type for the kmatmul share work
 * 
 * @param infos 
 * @param token_count 
 * @param head_dim 
 * @param embedding 
 * @param data_type 
 * @param size_dt 
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
void kmatmul_types_creation(
    svo_result * infos,
    size_t token_count,
    size_t head_dim,
    size_t embedding,
    MPI_Datatype data_type,
    int size_dt
);

/**
 * 
 * @param base_count 
 * @param token_count 
 * @param head_dim 
 * @param embedding 
 * @param data_type 
 * @param size_dt 
 * @param out_type 
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
void kmatmul_types_creation_base(
    int base_count,
    size_t token_count,
    size_t head_dim,
    size_t embedding,
    MPI_Datatype data_type,
    int size_dt,
    MPI_Datatype* out_type
);


/**
 * @brief Applies an MPI_Scatterv where data is shared as equitably as possible
 * among processes. In case of an overhead (e.g., non-divisible number -> 14/4),
 * the first processes share the surplus:
 *
 * Let:
 * N   -> total number of MPI processes in the communicator
 * T   -> total data elements to share (total_to_share)
 * R   -> Remainder of the integer division T / N (T % N)
 * Q[i] -> Number of elements received by process i
 *
 * The logic is:
 * Q[i] = (T / N) + 1, if process i is among the first R processes (i < R)
 * Q[i] = (T / N),     otherwise (i >= R)
 *
 * This ensures that the surplus (R elements) is distributed one by one
 * to the first R ranks. 
 *
 * @param sendbuffer The starting address of the send buffer on the sender process.
 * @param recvbuffer The starting address of the receive buffer on all processes.
 * @param total_to_share The total number of elements to distribute.
 * @param one_element_size The size in bytes of a single element/base block.
 * @param sender The rank of the sending process.
 * @param world The MPI communicator to use.
 * @param dtype The datatype of the elements being shared.
 * @return svo_result information of the work receive.
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
svo_result ScatterV_overhead(
    void* sendbuffer,
    void* recvbuffer,
    int total_to_share,
    int one_element_size,
    int sender,
    MPI_Comm world,
    MPI_Datatype dtype
);

/**
 * @brief Applies an MPI_Gatherv following the same data sharing rules as ScatterV_overhead.
 *
 * This function collects data using the same equitable distribution logic for
 * the receive counts, where the first R processes (R = total_to_gather % N)
 * contribute one extra element compared to the remaining processes.
 *
 * @param sendbuffer The starting address of the send buffer on all processes.
 * @param recvbuffer The starting address of the receive buffer on the receiver process only.
 * @param total_to_gather The total number of elements that will be gathered on the receiver.
 * @param bloc_size The size in bytes of a single element.
 * @param world_receiver The rank of the receiving process.
 * @param world The MPI communicator to use.
 * @param dtype The datatype of the elements being gathered.
 * @return int error status.
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
int GatherV_overhead(
    void* sendbuffer,
    void* recvbuffer,
    int total_to_gather, // Renommé 'total' en 'total_to_gather' pour clarté
    int bloc_size,       // C'est one_element_size de ScatterV
    int world_receiver,
    MPI_Comm world,
    MPI_Datatype dtype
);

/**
 * @brief Applies 2 gathers to collect non-contiguous structures of two different sizes.
 * Without the difficulty of non-contiguous types, a Gatherv would be enough. 
 * Here, the objective is to use a complex, non-contiguous type of two sizes,
 * @param sendbuffer The starting address of the send buffer.
 * @param recvbuffer The starting address of the receive buffer (relevant on receiver process only).
 * @param infos Structure containing block count, block size, the two necessary datatypes,  and the number of long and short processes.
 * @param receiver The rank of the receiving process (root).
 * @return int error status
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
int GatherV_overhead_cast(
    void* sendbuffer,
    void* recvbuffer,
    svo_result * infos,
    int receiver
);

/**
 * @brief Will split elements from the two buff into 2 communication world, in each world they will have a 
 * portion of the total they got, the amount of element in a processus should either be
 * total1 / (mpi_size/2) or total2 / (mpi_size/2), depending on their locality around the host
 * We split unit of total, but each unit is of size amount_element
 * Only the host should have both svo_result defined, for the slaves it will depends on the work they got.
 * 
 * @param buf1 Buffer with data to share they will use MPI_IN_PLACE for the sender
 * @param buf2 Buffer with data to share they will use MPI_IN_PLACE for the sender
 * @param total1 Size of the buffer
 * @param total2 Size of the buffer
 * @param amount_element1 amount of element within the corresponding buffer
 * @param amount_element2 amount of element within the corresponding buffer
 * @param dt1 datatype of one element
 * @param dt2 datatype of one element
 * @param host Process hosting both buffers
 * @param svo_fh result of the share
 * @param svo_sh result of the share
 * @return svo_result The last assign, should be use for slave to easely know what they have to do.
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
svo_result Scatterv_splitwork(
    void* buf1,
    void* buf2,
    size_t total1,
    size_t total2,
    size_t amount_element1, // the amount of element to send per total UNIT
    size_t amount_element2, // the amount of element to send per total UNIT
    MPI_Datatype dt1,
    MPI_Datatype dt2,
    int host, // The process that will send and will be the center of the
              // operation
    svo_result* svo_fh,
    svo_result* svo_sh
);


/**
 * @brief Applies an MPI_Gatherv to join the work results, corresponding to the split performed by Scatterv_splitwork.
 *
 * The results from both sub-communicators (first half and second half) are gathered back
 * onto the host process.
 *
 * @param buf1
 * @param buf2
 * @param fh Vector type for to be used for first work part.
 * @param sh Vector type for to be used for second work part.
 * @param svo_fh The partition information for the first work part.
 * @param svo_sh The partition information for the second work part.
 * @param host The process rank that receives the gathered data.
 * @return void
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
void Gatherv_joinwork(
    void* buf1,     
    void* buf2,     
    MPIT_vector fh, 
    MPIT_vector sh, 
    svo_result svo_fh,
    svo_result svo_sh, 
    int host 
);


/**
 * 
 * @brief Transform the world rank into the specific comm rank
 * 
 * @param world 
 * @param sub_comm 
 * @return int 
 * @deprecated \ref SHARE_LAYER_WORK_DEPRECATED
 */
int get_from_group(int world, MPI_Comm sub_comm);

/**
 * @brief Create 2 vectors types based of processed that will share an array of work like : lines*colunms
 * with a define type inside cells. Cells could be longer than 1 unit of the type.
 *
 * 
 * @param lines         Dimensions of repetition for the data
 * @param colunms       Dimensions that need be split. The one repeated on each line
 * @param cell_size     Amount of data inside a cell, 1 for simple type, could be length of a subarray
 * @param parts         Number of process sharing the data
 * @param data_type     The data type inside a cell
 * @param vectors       Struct to store both types and datalength (for offsets)
 */
void create_vector(
    int lines,
    size_t colunms,
    size_t cell_size,
    int parts,
    MPI_Datatype data_type,
    MPIT_vector* vectors
);


/**
 * @brief Instantiate cluster by creating and associating each process to their
 *      corresponding MPI_Comm. Also define heads of cluster, that share a MPI_Comm 
 *      to define the pipeline communication
 * 
 * @param size_cluster 
 * @param layers 
 * @return int
 */
int create_cluster(int size_cluster, int layers, int kv_head_count);

#endif
#endif
#include "mpi_aligner.h"
#include "transformer.h"
#ifdef PARALLEL
#include "transformer_predict_split.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int mpi_size;
extern int mpi_rank;
extern int iamhost;

layer_limit_t* layers_split = NULL;
int max_HLC = 0;

void set_layers_split(int np, int layers) {
    if (layers_split != NULL) {
        free(layers_split);
    }
    layers_split = malloc((np) * sizeof(layer_limit_t));
    for (int i = 0; i < np; i++) {
        layers_split[i].start = (i * layers) / np;
        layers_split[i].end = (((i + 1) * layers) / np) - 1;
        if (layers_split[i].end - layers_split[i].start + 1 > max_HLC) {
            max_HLC = layers_split[i].end - layers_split[i].start + 1;
        }
    }
}

#ifndef OMP_V4
inline int get_root(int l) {
    for (int i = 0; i <= l; i++) {
        if (l >= layers_split[i].start && l <= layers_split[i].end) {
            return (int)i;
        }
    }
    return -1;
}
#else
inline int get_root(int l) {
    for (int i = 0; i < total_cluster; i++) {
        if (l >= layers_split[i].start && l <= layers_split[i].end) {
            return (int)i;
        }
    }
    return -1;
}
#endif

void print_layers_split(int np) {
    for (int i = 0; i < np; i++) {
        printf(
            "Rank %d: layers %d to %d\n",
            i,
            layers_split[i].start,
            layers_split[i].end
        );
    }
}


#ifdef OMP_V4
// ÉLÉMENTS SPÉCIFIQUE À LA VERSION 4 QUI UTILISE TP ET PIPELINE


MPI_Comm localCluster;
MPI_Comm clusterHeads;

int localClusterID;
int total_cluster;
int cluster_rank;
int cluster_size;
int cowners_rank;
int cowners_size;



void debug_cluster_topology(int kv_head_count) {
    char buffer[2048];
    int offset = 0;
    
    // 1. On concatène tout dans la variable 'buffer'
    offset += snprintf(buffer + offset, sizeof(buffer) - offset, "--- [Process Global Rank: %d] ---\n", mpi_rank);
    offset += snprintf(buffer + offset, sizeof(buffer) - offset, "  > Local Cluster ID   : %d\n", localClusterID);
    offset += snprintf(buffer + offset, sizeof(buffer) - offset, "  > Rank in Cluster    : %d (sur %d)\n", cluster_rank, cluster_size);
    
    if (cowners_rank != -1) {
        offset += snprintf(buffer + offset, sizeof(buffer) - offset, "  > STATUS             : HEAD (Chef de cluster)\n");
        offset += snprintf(buffer + offset, sizeof(buffer) - offset, "  > ClusterHead Rank   : %d (sur %d chefs)\n", cowners_rank, cowners_size);
    } else {
        offset += snprintf(buffer + offset, sizeof(buffer) - offset, "  > STATUS             : WORKER\n");
    }
    if(layers_split != NULL){
        offset += snprintf(buffer + offset, sizeof(buffer) - offset, "  > Layers             : %d -> %d\n", layers_split[localClusterID].start, layers_split[localClusterID].end);
    }
    
    int base = kv_head_count / cluster_size;
    int rem = kv_head_count % cluster_size;
    int my_kv = (cluster_rank < rem) ? base + 1 : base;
    offset += snprintf(buffer + offset, sizeof(buffer) - offset, "  > KV Heads           : %d\n", my_kv);
    
    offset += snprintf(buffer + offset, sizeof(buffer) - offset, "-----------------------------------\n");
    
    // 2. Affichage atomique : un seul appel printf par processus
    printf("%s", buffer);
    
    // Sécurité pour forcer l'affichage immédiat
    fflush(stdout);
}

int create_cluster(int size_cluster, int layers, int kv_head_count){
    if(size_cluster <= 0) return -1;
    total_cluster = (mpi_size + size_cluster - 1) / size_cluster;
    
    int layers_per_cluster = layers/total_cluster;
    int leftover_layers = layers%total_cluster;
    
    // création des clusters
    int process_behind = 0;
    int amICH = 0;
    for(int i = 0 ; i < total_cluster; i ++){
        int process_in_this_cluster = size_cluster;
        if(process_behind + process_in_this_cluster > mpi_size)
        process_in_this_cluster = mpi_size - process_behind;
        
        // The process is inside this cluster
        if(mpi_rank >= process_behind && mpi_rank < process_behind+process_in_this_cluster){
            localClusterID = i;
            max_HLC = layers_per_cluster + ((i < leftover_layers) ? 1 : 0);
            cluster_size = process_in_this_cluster;
            if(mpi_rank == process_behind)
            amICH = 1;
        }
        process_behind += process_in_this_cluster;
    }
    // Créations des communicateurs par cluster + le communicateur des têtes de cluster pour le pipeline.
    MPI_Comm_split(MPI_COMM_WORLD, localClusterID, mpi_rank, &localCluster);
    MPI_Comm_rank(localCluster,&cluster_rank);
    MPI_Comm_split(MPI_COMM_WORLD, amICH, mpi_rank, &clusterHeads);
    if(amICH){
        MPI_Comm_rank(clusterHeads,&cowners_rank);
        MPI_Comm_size(clusterHeads,&cowners_size);
    }else{
        cowners_rank = -1;
        cowners_size = -1;
    }
    set_layers_split(total_cluster,layers);
    debug_cluster_topology(kv_head_count);
    return 1;
}
#endif







// ========================================================================================================================================
// .d8888. db   db  .d8b.  d8888b. d88888b      db       .d8b.  db    db d88888b d8888b.      db   d8b   db  .d88b.  d8888b. db   dD 
// 88'  YP 88   88 d8' `8b 88  `8D 88'          88      d8' `8b `8b  d8' 88'     88  `8D      88   I8I   88 .8P  Y8. 88  `8D 88 ,8P' 
// `8bo.   88ooo88 88ooo88 88oobY' 88ooooo      88      88ooo88  `8bd8'  88ooooo 88oobY'      88   I8I   88 88    88 88oobY' 88,8P   
//   `Y8b. 88~~~88 88~~~88 88`8b   88~~~~~      88      88~~~88    88    88~~~~~ 88`8b        Y8   I8I   88 88    88 88`8b   88`8b   
// db   8D 88   88 88   88 88 `88. 88.          88booo. 88   88    88    88.     88 `88.      `8b d8'8b d8' `8b  d8' 88 `88. 88 `88. 
// `8888Y' YP   YP YP   YP 88   YD Y88888P      Y88888P YP   YP    YP    Y88888P 88   YD       `8b8' `8d8'   `Y88P'  88   YD YP   YD 
                                                                                                                                  
                                                                                                                                  
// d8888b. d88888b d8888b. d8888b. d88888b  .o88b.  .d8b.  d888888b d88888b d8888b.                                                  
// 88  `8D 88'     88  `8D 88  `8D 88'     d8P  Y8 d8' `8b `~~88~~' 88'     88  `8D                                                  
// 88   88 88ooooo 88oodD' 88oobY' 88ooooo 8P      88ooo88    88    88ooooo 88   88                                                  
// 88   88 88~~~~~ 88~~~   88`8b   88~~~~~ 8b      88~~~88    88    88~~~~~ 88   88                                                  
// 88  .8D 88.     88      88 `88. 88.     Y8b  d8 88   88    88    88.     88  .8D                                                  
// Y8888D' Y88888P 88      88   YD Y88888P  `Y88P' YP   YP    YP    Y88888P Y8888D'                                                  
// ========================================================================================================================================

extern MPIC_split * MPI_COMM_SUBWORLD;

svo_result ScatterV_overhead(
    void* sendbuffer,
    void* recvbuffer,
    int total_to_share,
    int one_element_size,
    int world_sender,
    MPI_Comm world,
    MPI_Datatype dtype
) {
    
    int world_size;
    int rank;
    int sender = get_from_group(world_sender,world);
    MPI_Comm_size(world,&world_size);
    MPI_Comm_rank(world,&rank);
    
    // Combien d'éléments chaque preocess recoit
    int base = total_to_share / world_size;
    // Le reste à distribuer
    int reste = total_to_share % world_size;
    // numéro inférieur au reste alors 1 de plus
    int recvcount = base + (((rank - sender + world_size) % world_size) < reste ? 1 : 0);
    svo_result res = {base,recvcount, reste, world_size - reste, one_element_size, {MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,MPI_DATATYPE_NULL,0,0}, {MPI_COMM_NULL,MPI_COMM_NULL}, 0};
    size_t recvsize = recvcount*one_element_size;
    deb(printf("[%d] base:%d reste:%d recv_count:%d recvsize:%ld\n[%d] sender : l:%d w:%d\n",rank,base,reste,recvcount,recvsize,rank,sender,world_sender));
    if (rank == sender) {
        // avant d'envoyer on calcule les counts et offset
        int sends[world_size];
        int offset[world_size];
        for (int i = 0; i < world_size; i++) {
            int si = base + (((i - sender + world_size) % world_size) < reste ? 1 : 0);
            sends[i] = si * one_element_size;
            offset[i] = (i==0)? 0: sends[i-1]+offset[i-1];
        }
        MPI_Scatterv(
            sendbuffer,
            sends,
            offset,
            dtype,
            recvbuffer,
            recvsize,
            dtype,
            sender,
            world
        );
    } else {
        MPI_Scatterv(
            NULL, NULL, NULL, dtype, recvbuffer, recvsize, dtype, sender, world
        );
    }
    return res;
}

int GatherV_overhead(
    void* sendbuffer,
    void* recvbuffer,
    int total_to_gather,
    int bloc_size,       
    int world_receiver,
    MPI_Comm world,
    MPI_Datatype dtype
) {
    int world_size;
    int rank;
    int receiver = get_from_group(world_receiver,world);
    MPI_Comm_size(world,&world_size);
    MPI_Comm_rank(world,&rank);
    
    int base = total_to_gather / world_size;
    int reste = total_to_gather % world_size;
    
    int sendcount_logical = base + (((rank - receiver + mpi_size) % mpi_size) < reste ? 1 : 0);
    int sendcount_mpi = sendcount_logical * bloc_size;
    
    // if(!iamhost)
    deb(printf("[%d] base:%d reste:%d sendcount:%d sendsize:%d\n[%d] sender : %d\n",rank,base,reste,sendcount_logical,sendcount_mpi,rank,receiver));
    
    if (rank == receiver) {
        int recvs[world_size];
        int offset[world_size];
        
        for (int i = 0; i < mpi_size; i++) {
            // Nombre d'unités logiques que le rang i envoie
            int si_logical = base + (((i - receiver + mpi_size) % mpi_size) < reste ? 1 : 0);
            recvs[i] = si_logical * bloc_size; 
            offset[i] = (i==0)? 0: recvs[i-1]+offset[i-1];
        }
        
        MPI_Gatherv(
            sendbuffer,
            sendcount_mpi, // Compte en éléments de dtype
            dtype,
            recvbuffer,
            recvs,
            offset,
            dtype,
            receiver,
            world
        );
    } else {
        MPI_Gatherv(
            sendbuffer,
            sendcount_mpi, // Compte en éléments de dtype
            dtype,
            NULL, NULL, NULL, // Les arguments de réception sont ignorés
            dtype,
            receiver,
            world
        );
    }
    return MPI_SUCCESS;
}
svo_result Scatterv_splitwork(
    void * buf1, void * buf2,
    size_t total1, size_t total2,
    size_t amount_element1,
    size_t amount_element2,
    MPI_Datatype dt1, MPI_Datatype dt2,
    int host,
    svo_result *svo_fh, svo_result *svo_sh
){
    MPI_Comm first_half;
    MPI_Comm second_half;
    svo_result n;
    first_half  = MPI_COMM_SUBWORLD[host].fh_world;
    second_half = MPI_COMM_SUBWORLD[host].sh_world;
    #pragma omp sections 
    {
        // Le communicateur fh_world est MPI_COMM_NULL pour les processus qui ne sont pas dans ce sous-groupe.
        #pragma omp section
        if (first_half != MPI_COMM_NULL) {
            // Will work on the first half
            svo_result tn = ScatterV_overhead(buf1, (host == mpi_rank) ? MPI_IN_PLACE : buf1, 
            total1, amount_element1, host, first_half, dt1);
            tn.color = 1;
            (*svo_fh) = tn;
            if(mpi_rank != host)
            n = tn;
        }
        #pragma omp section
        if (second_half != MPI_COMM_NULL) {
            // Work on the other.
            svo_result tn = ScatterV_overhead(buf2, (host == mpi_rank) ? MPI_IN_PLACE : buf2, 
            total2, amount_element2, host, second_half, dt2);
            tn.color = 2;
            (*svo_sh) = tn;
            if(host == mpi_rank)
            n = tn;
        }
        
    }
    return n;
}


int get_from_group(int world, MPI_Comm sub_comm){
  // 1. Obtenir le groupe du communicateur global (MPI_COMM_WORLD)
  MPI_Group world_group_global;
  MPI_Comm_group(MPI_COMM_WORLD, &world_group_global);
  
  // 2. Obtenir le groupe du communicateur local ('world')
  MPI_Group world_group_local;
  MPI_Comm_group(sub_comm, &world_group_local);
  
  // 3. Traduire le rang global (sender) en un rang local (world_sender_rank)
  // MPI_Group_translate_ranks(groupe_source, nombre_de_rangs, tableau_rangs_source, groupe_destination, tableau_rangs_destination)
  int group = world;
  
  // Le rang global 'sender' est traduit en son rang local 'world_sender_rank' dans 'world_group_local'
  MPI_Group_translate_ranks(
      world_group_global, // Groupe source: MPI_COMM_WORLD
      1,                  // Nous traduisons un seul rang
      &world, // Le rang à traduire
      world_group_local,  // Groupe destination: le sous-communicateur 'world'
      &group  // Résultat: le rang local de l'expéditeur
  );
  
  // 4. Libérer les groupes temporaires
  MPI_Group_free(&world_group_global);
  MPI_Group_free(&world_group_local);
  return group;
}

/**
* @brief Ceci est la fonction que chaque moitié appel.
* On fait donc partie d'un Communicateur particulier et on veut envoyer à notre
* rang 0 local soit un vecteur long soit un vecteur court; en  fonction de notre position et du
* reste à calculer. L'appel se fait forcément MPI_IN_PLACE pour le host. il faut faire un
* offset de la quantité de donnée que pose les vecteur_long et vecteur_short 
* 
*/
void Gatherv_world_vectors(
    void * sendbuf,
    MPI_Comm subworld,
    MPIT_vector vectors,
    int nlong,
    int islong
){
    int local_rank, local_size;
    MPI_Comm_rank(subworld, &local_rank);
    MPI_Comm_size(subworld, &local_size);
    size_t tosend = islong;
    size_t total_receive = 0;
    if(local_rank==0){ // We're the host
        int recv[local_size];   // Either 1 or 0 if the process is long
        int displs[local_size]; // Either 1 or 0 if the previous process is long
        for(int i = 0; i  < local_size; i++){
            recv[i] = i < nlong;
            total_receive += recv[i];
            displs[i] = (i==0) ? 0 : recv[i-1];
        }
        MPI_Gatherv(MPI_IN_PLACE, tosend, vectors.vlong, sendbuf, recv, displs, vectors.vlong, 0, subworld);
    }
    else // slave
    MPI_Gatherv(sendbuf, tosend, vectors.vlong, NULL, NULL, NULL, NULL, 0, subworld);
    tosend = !islong;
    if(local_rank == 0){
        // Offset the sendbuf to account for the long vectors
        void * offset_buff = (char*)sendbuf+nlong*vectors.blocklen_long;
        int recv[local_size];
        int displs[local_size];
        for(int i =0; i < local_size;i++){
            recv[i] = i >= nlong;
            total_receive += recv[i];
            displs[i] = (i == 0) ? 0 : recv[i-1];
        }
        MPI_Gatherv(MPI_IN_PLACE, tosend, vectors.vshort, offset_buff, recv, displs, vectors.vshort,0, subworld);
    }
    else
    {
        MPI_Gatherv(sendbuf, tosend, vectors.vshort, NULL, NULL, NULL, NULL, 0, subworld);
    }
    
    if(!local_rank)
    deb(printf("[%d] total : %ld \n",mpi_rank, total_receive));
}


void Gatherv_joinwork(
    void * buf1, void * buf2,
    MPIT_vector fh, MPIT_vector sh,
    svo_result svo_fh, svo_result svo_sh,
    int host
){
    MPI_Comm first_half, second_half;
    // Lecture des communicateurs pour ce processus host
    first_half  = MPI_COMM_SUBWORLD[host].fh_world;
    second_half = MPI_COMM_SUBWORLD[host].sh_world;
    int local_rank_fh, local_rank_sh;
    // Ceux qui font partie de la première moitié
    if(first_half != MPI_COMM_NULL){
        MPI_Comm_rank(first_half,&local_rank_fh);
        // Utilise les informations de svo_fh pour le rassemblement
        // Pour les travailleurs, buf1 est le buffer d'envoi. Pour l'hôte, c'est le buffer de réception.
        Gatherv_world_vectors(
            buf1, first_half, fh, svo_fh.n_long, svo_fh.count == (svo_fh.base_count+1)
        );
        deb(printf("first half done\n"));
    }
    
    if(second_half != MPI_COMM_NULL){
        MPI_Comm_rank(second_half,&local_rank_sh);
        // Pour les travailleurs, buf2 est le buffer d'envoi. Pour l'hôte, c'est le buffer de réception.
        Gatherv_world_vectors(
            buf2, second_half, sh, svo_sh.n_long, svo_sh.count == (svo_sh.base_count+1)
        );
    }
}

void create_vector(
    int lines,
    size_t colunms,
    size_t cell_size,
    int parts,
    MPI_Datatype data_type,
    MPIT_vector* vectors
) {
    vectors->unit_type = data_type;
    
    int base_size;
    MPI_Type_size(data_type, &base_size);
    
    size_t amount_short = colunms / parts;
    size_t left_over = colunms % parts;
    size_t amount_long = (left_over > 0) ? amount_short + 1 : amount_short;
    
    vectors->blocklen_short =  (amount_short * cell_size) * base_size;
    vectors->blocklen_long  =  (amount_long * cell_size) * base_size;
    
    MPI_Datatype vshort_full_length, vlong_full_length;
    
    // ---- TYPE COURT ----
    MPI_Type_vector(
        lines,
        amount_short * cell_size,
        colunms * cell_size,
        data_type,
        &vshort_full_length
    );
    
    MPI_Type_create_resized(
        vshort_full_length, 0, vectors->blocklen_short, &vectors->vshort
    );
    
    MPI_Type_commit(&vectors->vshort);
    MPI_Type_free(&vshort_full_length);
    
    // ---- TYPE LONG ----
    if (amount_long != amount_short) {
        
        MPI_Type_vector(
            lines,
            amount_long * cell_size,
            colunms * cell_size,
            data_type,
            &vlong_full_length
        );
        
        MPI_Type_create_resized(
            vlong_full_length, 0, vectors->blocklen_long, &vectors->vlong
        );
        
        MPI_Type_commit(&vectors->vlong);
        MPI_Type_free(&vlong_full_length);
        
    } else {
        // pas besoin d’un deuxième type
        vectors->vlong = vectors->vshort;
    }
}
#endif
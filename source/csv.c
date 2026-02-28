#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <sys/time.h>
#include <sys/resource.h>


#ifndef __VERSION_OMP
#define __VERSION_OMP "NONE"
#endif

#ifdef OMP_V1
#undef __VERSION_OMP
#define __VERSION_OMP "V1"
#endif

#ifdef OMP_V2
#undef __VERSION_OMP
#define __VERSION_OMP "V2"
#endif


extern long qmatmult, kmatmul, vmatmul, ropeq, ropek, allqhead;
extern long finalmatmul, residual, ffnfc, ffnup, swiglu, ffnout;
extern long resconnection, classifierlogits;

// Fonction pour écrire une ligne dans le fichier CSV
void append_to_csv(size_t t,size_t token_count,size_t generated_count, double prefill, double decode,const char *filename) {
    FILE *file = fopen(filename, "a");
    if (file == NULL) {
        perror("Erreur lors de l'ouverture du fichier");
        return;
    }

    // Écrire l'en-tête si le fichier est vide
    fseek(file, 0, SEEK_END);
    long size = ftell(file);
    if (size == 0) {
        fprintf(file, "version,thread,time_prefill,time_generation,qmatmult,kmatmul,vmatmul,ropeq,ropek,allqhead,finalmatmul,residual,ffnfc,ffnup,swiglu,ffnout,resconnection,classifierlogits\n");
    }
    // Écrire les données dans le fichier CSV
    fprintf(file, "\n%s,%zu,%.3f,%.3f,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld",
            __VERSION_OMP,
            t,
            token_count/prefill,
            (generated_count-1)/decode,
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

    fclose(file);
}
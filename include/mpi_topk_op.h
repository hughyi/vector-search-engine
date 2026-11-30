// mpi_topk_op.h -- top-k merging as an MPI reduction.
//
// [CSCI596: MPI global operations] One element of the MPI datatype is one
// query's whole sorted list: k (dist, id) pairs, MPI_Type_contiguous(k,
// MPI_FLOAT_INT). The user-defined MPI_Op merges two such lists into the k
// best (merge_topk_pair), so MPI_Reduce(..., count = nq, ...) leaves the
// global top-k of every query on the root, combined along MPI's reduction
// tree instead of gathered and merged on one rank.
#pragma once

#include <mpi.h>

namespace vs {

struct TopkMpiOp {
  MPI_Datatype type = MPI_DATATYPE_NULL;  // one query's k results
  MPI_Op op = MPI_OP_NULL;                // merge two lists, keep the k best
};

TopkMpiOp topk_mpi_op_create(int k);
void topk_mpi_op_free(TopkMpiOp* t);

}  // namespace vs

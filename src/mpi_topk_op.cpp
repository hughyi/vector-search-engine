// mpi_topk_op.cpp -- see mpi_topk_op.h.
#include "mpi_topk_op.h"

#include "common.h"
#include "topk_merge.h"

namespace vs {

namespace {

// MPI_User_function: inout[i] = merge(in[i], inout[i]) for len elements.
// k comes from the datatype's size (8 bytes per (dist, id) pair), so the
// function needs no global state.
void merge_fn(void* in, void* inout, int* len, MPI_Datatype* type) {
  int bytes = 0;
  MPI_Type_size(*type, &bytes);
  const int k = bytes / static_cast<int>(sizeof(Neighbor));
  merge_topk_pair(static_cast<const Neighbor*>(in), static_cast<Neighbor*>(inout), *len, k);
}

}  // namespace

TopkMpiOp topk_mpi_op_create(int k) {
  TopkMpiOp t;
  MPI_CHECK(MPI_Type_contiguous(k, MPI_FLOAT_INT, &t.type));
  MPI_CHECK(MPI_Type_commit(&t.type));
  // commute = 1: (dist, id) is a total order, so the merge is commutative
  // and MPI may combine the ranks' lists in any order.
  MPI_CHECK(MPI_Op_create(&merge_fn, 1, &t.op));
  return t;
}

void topk_mpi_op_free(TopkMpiOp* t) {
  if (t->op != MPI_OP_NULL) MPI_CHECK(MPI_Op_free(&t->op));
  if (t->type != MPI_DATATYPE_NULL) MPI_CHECK(MPI_Type_free(&t->type));
}

}  // namespace vs

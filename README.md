# ACA Project: parallel matrix operations with MPI

Course project for Advanced Computer Architecture. It parallelises two dense linear-algebra kernels with MPI and measures how they scale.

| File | What it does |
|---|---|
| `matrix_multiplication.c` | Row-block matrix multiplication (`MPI_Scatterv` of A, `MPI_Bcast` of B, gather of C) |
| `matrix_inversion.c` | Matrix inversion via LU decomposition, with columns of the inverse split across processes |
| `*_strong_scalability.c` | Same kernels at a fixed problem size, for strong-scaling measurements |

Test matrices are generated with a fixed seed. The inversion uses diagonally dominant matrices, so LU needs no pivoting.

## Build and run

```bash
mpicc -O2 -o matmul matrix_multiplication.c -lm
mpirun -np 4 ./matmul
```

The other programs build the same way.

from math_rep.modules.mode_spec import ModeSpec

MODE = ModeSpec(
    label="🔢 Matrix workbench",
    keywords=("matrix", "matrices", "eigenvalue", "eigenvector", "eigenvalues", "eigenvectors", "determinant", "inverse matrix", "rref", "row reduce", "gaussian elimination",
              "linear system", "system of equations", "singular value", "svd", "diagonalize", "diagonalise", "jordan form", "null space", "nullspace", "rank of",
              "matrix exponential", "jacobian", "hessian", "gram schmidt", "lu decomposition", "qr decomposition", "cholesky",
              "transition matrix", "normal modes", "principal component", "pca", "positive definite", "quadratic form", "change of basis", "kronecker", "3d matrix", "tensor array"),
    module="ui.matrix", function="render_matrix_workbench_tab",
    needs_client=False,
    order=125,
    group="Solve",
)

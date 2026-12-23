# quil-ml

Trainable quantum layers in Common Lisp. A layer is trained on the Mac GPU with
[MLX](https://github.com/ml-explore/mlx) and then checked, gate by gate, as
circuits in Rigetti's [QVM](https://github.com/quil-lang/qvm).

The layer cuts its input into slices of 4 numbers, the amplitudes of 2 qubits,
and applies a separate trainable two-qubit gate to each slice. The gates use the
Cayley transform, as in [Cayley Unitary Adapters](https://arxiv.org/abs/2605.05914),
which gives 6 parameters per gate.

The exported gates are recomputed in double precision, which quilc needs to
compile them. Each one compiles to 2 CZ gates plus single-qubit gates.

Two-qubit gates are 4x4 matrices, so this is ordinary classical computation. QVM
shows that the trained layer is a valid circuit; it does not make it faster.

## Requirements

- An Apple Silicon Mac, SBCL and Quicklisp
- `brew install mlx-c` (tested with mlx-c 0.8.0_3 and MLX 0.33.0)
- In `~/quicklisp/local-projects`: `quilc`, `qvm`, `magicl`, and the MLX bindings
  with support for `window_size`:

  ```bash
  git clone -b fix/sdpa-window-size https://github.com/pstnotpd/mlx.git
  ```

## Commands

```bash
./quil-ml.sh start --blocks 1024 --steps 500   # prints a run id
./quil-ml.sh status ID
./quil-ml.sh stop ID          # ends early and still saves the layer
./quil-ml.sh verify ID        # compare the saved layer with QVM again
./quil-ml.sh quil ID 0        # block 0 as a Quil program
./quil-ml.sh test
```

`./quil-ml.sh help` lists the options. The executable is built on first use.

Without `--data`, the layer learns to imitate a hidden random layer, which is
only a test of the training. To use your own data, pass a safetensors file with
float arrays `x` and `y`, both of shape (rows, 4 x blocks). The last tenth of the
rows is used for validation.

## Runs

Each run is a directory in `~/.quil-ml/runs` (or `$QUIL_ML_HOME/runs`) with
`status.json`, `layer.safetensors` and, for background runs, `log`. The state is
`starting`, `running`, `done`, `stopped`, `failed` or `died`. `loss` is the mean
squared error on the validation rows, and `qvm_difference` the largest difference
between an MLX and a QVM amplitude.

## From Lisp

```lisp
(ql:quickload :quil-ml)
(in-package :quil-ml)
(let* ((data (teacher-data 32)) (layer (cayley-layer 32)))
  (train layer data :steps 400)
  (verify-layer layer))
```

Load `quil-ml` before using MLX. It turns off a reduced-precision mode that MLX
uses by default on recent GPUs, which MLX only allows before its first matrix
product. `train` signals an error if that came too late.

A layer is an `mlx.nn` module, so it can be part of a larger model.

;;;; package.lisp

(defpackage #:quil-ml
  (:use #:cl)
  (:local-nicknames (#:mx #:mlx) (#:nn #:mlx.nn) (#:optim #:mlx.optimizers)
                    (#:random #:mlx.random) (#:jzon #:com.inuoe.jzon))
  (:export #:cayley-layer #:block-count #:block-matrices #:save-layer #:load-layer
           #:block-quil #:verify-layer
           #:teacher-data #:load-data #:train
           #:ensure-full-precision #:main))

(in-package #:quil-ml)

;;; On recent Apple GPUs MLX multiplies float32 matrices in a faster mode that
;;; keeps only about 3 digits. MLX reads this variable once, at the first matrix
;;; product, so it is set here and again when a saved executable starts.

(defun request-full-precision ()
  (sb-posix:setenv "MLX_ENABLE_TF32" "0" 1))

(request-full-precision)

(defun ensure-full-precision ()
  "Signal an error if GPU matrix products are less accurate than float32.
That happens when MLX was already used before quil-ml was loaded."
  (request-full-precision)
  (mx:with-scope ()
    (let* ((a (random:normal :shape '(64 64) :key (random:key 0)))
           (gpu (mx:matmul a a))
           (cpu (mx:matmul a a :stream :cpu))
           (err (mx:item (mx:divide (mx:max (mx:abs (mx:subtract gpu cpu))) (mx:max (mx:abs cpu))))))
      (when (> err 1e-5)
        (error "MLX is using reduced precision (relative error ~,1E). Restart Lisp and load quil-ml before using MLX." err))
      err)))

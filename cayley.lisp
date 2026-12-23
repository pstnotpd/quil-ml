;;;; cayley.lisp -- a layer of independent two-qubit gates
;;;;
;;;; The input is cut into slices of 4 numbers, the amplitudes of 2 qubits.
;;;; Each slice is multiplied by its own orthogonal matrix
;;;;   Q = (I+A)^-1 (I-A),  A = W - W^T,
;;;; which has 6 free parameters (W stores 16 numbers, but only A matters).

(in-package #:quil-ml)

(defun cayley (w)
  "Orthogonal matrices for the weights W, shape (blocks 4 4).
MLX has no gradient for matrix inverses. For a skew-symmetric 4x4 A the
Cayley-Hamilton theorem gives A^4 + s A^2 + p I = 0, with s half the sum of
squares of A and p its determinant, and from that
  (I+A)^-1 = (I-A) (A^2 + (1+s) I) / (1+s+p)."
  (let* ((eye (mx:eye 4))
         (a (mx:subtract w (mx:swapaxes w -1 -2)))
         (a2 (mx:matmul a a))
         (i-a (mx:subtract eye a))
         (s (mx:multiply 0.5 (mx:sum (mx:square a) :axis '(1 2) :keepdims t)))
         (p (mx:multiply 0.25 (mx:subtract (mx:multiply 2.0 (mx:square s))
                                           (mx:sum (mx:square a2) :axis '(1 2) :keepdims t))))
         (c (mx:add 1.0 s)))
    (mx:divide (mx:matmul (mx:matmul i-a i-a) (mx:add a2 (mx:multiply c eye)))
               (mx:add c p))))

(nn:defmodule cayley-module () ())

(defun cayley-layer (blocks &key (scale 0.01) weight)
  "A trainable layer mapping (batch, 4*BLOCKS) to the same shape. It starts
near the identity, or from WEIGHT, an array of shape (blocks 4 4)."
  (check-type blocks (integer 1))
  (let ((layer (make-instance 'cayley-module)))
    (nn:register layer :weight
                 (or weight (mx:eval (mx:multiply scale (random:normal :shape (list blocks 4 4))))))
    layer))

(defun block-count (layer) (first (mx:shape (nn:child layer :weight))))

(defun block-matrices (layer)
  "The gate matrices as an MLX array of shape (blocks 4 4)."
  (cayley (nn:child layer :weight)))

(defmethod nn:forward ((layer cayley-module) &rest args)
  (destructuring-bind (x) args
    (let ((n (mx:dim x 0)) (blocks (block-count layer)))
      (unless (= (mx:dim x 1) (* 4 blocks))
        (error "The input has ~D columns; a layer of ~D blocks needs ~D" (mx:dim x 1) blocks (* 4 blocks)))
      ;; (batch 4B) -> (B 4 batch), multiply, and back
      (let ((columns (mx:transpose (mx:reshape x (list n blocks 4)) :axes '(1 2 0))))
        (mx:reshape (mx:transpose (mx:matmul (block-matrices layer) columns) :axes '(2 0 1))
                    (list n (* 4 blocks)))))))

(defun save-layer (layer file)
  (mx:save-safetensors file (list (cons "weight" (nn:child layer :weight)))))

(defun load-layer (file)
  (unless (probe-file file) (error "No layer file ~A" file))
  (let* ((w (or (gethash "weight" (mx:load-safetensors file))
                (error "~A has no array named \"weight\"" file)))
         (shape (mx:shape w)))
    (unless (and (= (length shape) 3) (equal (rest shape) '(4 4)))
      (error "The weight in ~A has shape ~A, not (blocks 4 4)" file shape))
    (cayley-layer (first shape) :weight (mx:eval w))))

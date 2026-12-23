;;;; circuit.lisp -- the layer as Quil programs, compared with QVM

(in-package #:quil-ml)

;;; quilc rejects a gate that is only unitary to single precision, so circuits
;;; use matrices recomputed from the weights in double precision.

(defun product (a b)
  (let ((r (make-array '(4 4))))
    (dotimes (i 4 r)
      (dotimes (j 4)
        (setf (aref r i j) (loop :for k :below 4 :sum (* (aref a i k) (aref b k j))))))))

(defun exact-matrix (weights index)
  "The matrix of block INDEX in double precision; the same formula as CAYLEY."
  (flet ((build (f) (let ((m (make-array '(4 4))))
                      (dotimes (i 4 m) (dotimes (j 4) (setf (aref m i j) (funcall f i j))))))
         (norm2 (m) (loop :for i :below 16 :sum (expt (row-major-aref m i) 2)))
         (eye (i j) (if (= i j) 1d0 0d0)))
    (let* ((a (build (lambda (i j) (- (float (aref weights index i j) 1d0)
                                      (float (aref weights index j i) 1d0)))))
           (a2 (product a a))
           (i-a (build (lambda (i j) (- (eye i j) (aref a i j)))))
           (s (/ (norm2 a) 2))
           (p (/ (- (* 2 s s) (norm2 a2)) 4)))
      (product (product i-a i-a)
               (build (lambda (i j) (/ (+ (aref a2 i j) (* (+ 1 s) (eye i j))) (+ 1 s p))))))))

(defun weights (layer) (mx:to-lisp (nn:child layer :weight)))

(defun matrix-quil (weights index)
  "Quil program for one gate. Qubit 0 is the low bit of the slice position."
  (let ((m (exact-matrix weights index)))
    (with-output-to-string (s)
      (format s "DEFGATE CAYLEY:~%")
      (dotimes (i 4)
        (format s "    ~{~,16F~^, ~}~%" (loop :for j :below 4 :collect (aref m i j))))
      (format s "~%CAYLEY 1 0~%"))))

(defun block-quil (layer index)
  "Quil program for block INDEX of LAYER."
  (unless (and (integerp index) (< -1 index (block-count layer)))
    (error "The block must be a number from 0 to ~D" (1- (block-count layer))))
  (matrix-quil (weights layer) index))

(defun run-block (vm quil input)
  "Final amplitudes of the program QUIL on the 4 amplitudes INPUT."
  ;; AMPLITUDES is internal to qvm (checked against qvm 2026-12-10)
  (let ((amplitudes (qvm::amplitudes vm)))
    (dotimes (i 4) (setf (aref amplitudes i) (coerce (aref input i) '(complex double-float))))
    (qvm:load-program vm (cl-quil:parse-quil quil))
    (qvm:run vm)
    (qvm::amplitudes vm)))

(defun verify-layer (layer &key (tolerance 1d-5) programs)
  "Run every block in QVM on a random normalised input and compare with MLX.
Returns the largest difference, whether it is within TOLERANCE, and the block
with that difference. PROGRAMS replaces the Quil programs, for testing."
  (let* ((blocks (block-count layer))
         (x (random:normal :shape (list blocks 4)))
         (x (mx:divide x (mx:sqrt (mx:sum (mx:square x) :axis 1 :keepdims t))))
         (y (mx:to-lisp (mx:reshape (funcall layer (mx:reshape x (list 1 (* 4 blocks)))) (list blocks 4))))
         (x (mx:to-lisp x))
         (weights (weights layer))
         (vm (qvm:make-qvm 2))
         (input (make-array 4)) (worst 0d0) (worst-block 0))
    (dotimes (b blocks)
      (dotimes (i 4) (setf (aref input i) (aref x b i)))
      (let ((out (run-block vm (if programs (elt programs b) (matrix-quil weights b)) input)))
        (dotimes (i 4)
          (let ((d (abs (- (aref out i) (aref y b i)))))
            (when (> d worst) (setf worst d worst-block b))))))
    (values worst (<= worst tolerance) worst-block)))

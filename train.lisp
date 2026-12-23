;;;; train.lisp -- data and the training loop

(in-package #:quil-ml)

(defstruct data x y valid-x valid-y)

(defun split-data (x y)
  "Keep the last tenth of the rows (at least one) for validation."
  (let* ((n (mx:dim x 0)) (cut (- n (max 1 (floor n 10)))))
    (when (< n 2) (error "At least 2 rows of data are needed"))
    (let ((d (make-data :x (mx:ref x (list 0 cut)) :y (mx:ref y (list 0 cut))
                        :valid-x (mx:ref x (list cut n)) :valid-y (mx:ref y (list cut n)))))
      (mx:eval (data-x d) (data-y d) (data-valid-x d) (data-valid-y d))
      d)))

(defun teacher-data (blocks &key (samples 512))
  "Random inputs, with outputs from a hidden layer of the same size."
  (let ((x (random:normal :shape (list samples (* 4 blocks)))))
    (split-data x (funcall (cayley-layer blocks :scale 0.4) x))))

(defun load-data (file)
  "Read arrays \"x\" and \"y\", both (rows, 4*blocks), from a safetensors file."
  (unless (probe-file file) (error "No data file ~A" file))
  (let* ((arrays (mx:load-safetensors file))
         (x (gethash "x" arrays)) (y (gethash "y" arrays)))
    (unless (and x y) (error "~A must contain arrays named \"x\" and \"y\"" file))
    (unless (and (equal (mx:shape x) (mx:shape y)) (= 2 (length (mx:shape x)))
                 (plusp (mx:dim x 1)) (zerop (mod (mx:dim x 1) 4)))
      (error "\"x\" and \"y\" must have the same shape (rows, 4*blocks)"))
    (split-data (mx:astype x :float32) (mx:astype y :float32))))

(defun loss (layer x y)
  (mx:mean (mx:square (mx:subtract (funcall layer x) y))))

(defun validation-loss (layer data)
  (mx:with-scope () (mx:item (loss layer (data-valid-x data) (data-valid-y data)))))

(defun train (layer data &key (steps 500) (learning-rate 0.02) (batch-size 64)
                              (report-every 50) (report (constantly t)))
  "Train LAYER with Adam and a cosine learning rate. REPORT is called with the
step and the validation loss, first at step 0; training stops early when it
returns NIL. Returns the last validation loss and the number of steps done."
  (ensure-full-precision)
  (let ((optimizer (optim:adam (optim:cosine-decay learning-rate steps)))
        (step-function (nn:value-and-grad layer (lambda (x y) (loss layer x y))))
        (rows (mx:dim (data-x data) 0))
        (last-loss nil))
    (flet ((report (step)
             (setf last-loss (validation-loss layer data))
             (when (or (sb-ext:float-nan-p last-loss) (sb-ext:float-infinity-p last-loss))
               (error "The loss is no longer a finite number at step ~D; try a lower learning rate" step))
             (funcall report step last-loss)))
      (unless (report 0) (return-from train (values last-loss 0)))
      (loop :for step :from 1 :to steps
            :do (mx:with-scope ()
                  (let ((rows (random:randint 0 rows :shape (list batch-size))))
                    (multiple-value-bind (l gradients)
                        (funcall step-function (mx:take (data-x data) rows :axis 0)
                                 (mx:take (data-y data) rows :axis 0))
                      (declare (ignore l))
                      (optim:update optimizer layer gradients)
                      (mx:eval (nn:parameters layer)))))
                (when (and (or (zerop (mod step report-every)) (= step steps))
                           (not (report step)))
                  (return (values last-loss step)))
            :finally (return (values last-loss steps))))))

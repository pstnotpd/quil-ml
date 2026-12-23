;;;; runs.lisp -- run directories
;;;;
;;;; A run is a directory under ~/.quil-ml/runs (or $QUIL_ML_HOME/runs) with
;;;;   status.json         rewritten atomically while training
;;;;   layer.safetensors   the weights, written at the end
;;;;   stop                created by `quil-ml.sh stop`; training then ends
;;;; so other programs can follow a run by reading files.

(in-package #:quil-ml)

(defun obj (&rest kvs)
  (let ((h (make-hash-table :test #'equal)))
    (loop :for (k v) :on kvs :by #'cddr :do (setf (gethash k h) v))
    h))

(defun runs-directory ()
  (let ((home (uiop:getenv "QUIL_ML_HOME")))
    (merge-pathnames "runs/" (if (and home (plusp (length home)))
                                 (uiop:ensure-directory-pathname home)
                                 (merge-pathnames ".quil-ml/" (user-homedir-pathname))))))

(defun run-directory (id)
  (unless (and (plusp (length id)) (every (lambda (c) (or (alphanumericp c) (char= c #\-))) id))
    (error "Not a run id: ~A" id))
  (merge-pathnames (concatenate 'string id "/") (runs-directory)))

(defun run-file (id name) (merge-pathnames name (run-directory id)))

(defun write-status (id status)
  (let ((file (run-file id "status.json")) (new (run-file id "status.new")))
    (ensure-directories-exist file)
    (with-open-file (s new :direction :output :if-exists :supersede)
      (write-line (jzon:stringify status) s))
    (sb-posix:rename (uiop:native-namestring new) (uiop:native-namestring file))
    status))

(defun train-run (id &key (blocks 1024) (steps 500) (learning-rate 0.02) (batch-size 64) (seed 0) data)
  "Train a layer as run ID, check it in QVM and return the final status."
  (let ((status (obj "id" id "state" "running" "pid" (sb-posix:getpid) "steps" steps "step" 0
                     "learning_rate" learning-rate "seed" seed "data" (or data "teacher")))
        (start (get-internal-real-time)))
    (flet ((put (&rest kvs)
             (loop :for (k v) :on kvs :by #'cddr :do (setf (gethash k status) v))
             (setf (gethash "seconds" status)
                   (/ (round (* 100 (- (get-internal-real-time) start)) internal-time-units-per-second) 100d0))
             (write-status id status)))
      (put)
      (handler-case
          (progn
            (random:seed seed)
            (let* ((data (if data (load-data data) (teacher-data blocks)))
                   (layer (cayley-layer (floor (mx:dim (data-x data) 1) 4))))
              (put "blocks" (block-count layer) "parameters" (* 6 (block-count layer)))
              (multiple-value-bind (loss done)
                  (train layer data :steps steps :learning-rate learning-rate :batch-size batch-size
                                    :report-every (max 1 (floor steps 20))
                                    :report (lambda (step loss)
                                              (when (zerop step) (put "initial_loss" loss))
                                              (put "step" step "loss" loss)
                                              (not (probe-file (run-file id "stop")))))
                (save-layer layer (run-file id "layer.safetensors"))
                (multiple-value-bind (difference ok) (verify-layer layer)
                  (put "state" (if (< done steps) "stopped" "done") "loss" loss
                       "qvm_difference" difference "qvm_ok" ok)))))
        (error (e) (put "state" "failed" "error" (princ-to-string e)))))
    status))

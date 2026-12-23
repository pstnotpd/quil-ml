;;;; main.lisp -- commands of the quil-ml executable. Results are JSON on stdout.

(in-package #:quil-ml)

(defun parse-number (text name type)
  (let ((n (handler-case (let ((*read-eval* nil) (*read-default-float-format* 'single-float))
                           (and (every (lambda (c) (find c "0123456789.eE+-")) text) (read-from-string text)))
             (error () nil))))
    (unless (and (typep n type) (or (plusp n) (and (eql n 0) (string= name "seed"))))
      (error "--~A needs a positive ~:[number~;whole number~], not ~A" name (eq type 'integer) text))
    n))

(defun parse-options (args)
  (loop :for (option value) :on args :by #'cddr
        :for name := (string-left-trim "-" option)
        :for (key type) := (cdr (assoc name '(("blocks" :blocks integer) ("steps" :steps integer)
                                              ("batch-size" :batch-size integer) ("seed" :seed integer)
                                              ("learning-rate" :learning-rate real) ("data" :data string))
                                       :test #'string=))
        :unless (and key (uiop:string-prefix-p "--" option)) :do (error "Unknown option ~A" option)
        :unless value :do (error "~A needs a value" option)
        :append (list key (cond ((eq type 'string) value)
                                ((eq type 'real) (coerce (parse-number value name type) 'single-float))
                                (t (parse-number value name type))))))

(defun print-json (value) (write-line (jzon:stringify value :pretty t)))

(defun train-command (id options)
  "Mistakes in the options are recorded as a failed run too."
  (handler-case (apply #'train-run id (parse-options options))
    (error (e) (write-status id (obj "id" id "state" "failed" "error" (princ-to-string e))))))

(defun command (args)
  "Run one command; returns true on success."
  (destructuring-bind (&optional name id &rest rest) args
    (cond ((and (equal name "train") id)
           (let ((status (train-command id rest)))
             (print-json status)
             (not (equal (gethash "state" status) "failed"))))
          ((and (equal name "verify") id (null rest))
           (ensure-full-precision)
           (let ((layer (load-layer (run-file id "layer.safetensors"))))
             (multiple-value-bind (difference ok worst) (verify-layer layer)
               (print-json (obj "id" id "blocks" (block-count layer) "qvm_difference" difference
                                "qvm_ok" ok "worst_block" worst))
               ok)))
          ((and (equal name "quil") id (= 1 (length rest)))
           (ensure-full-precision)
           (write-string (block-quil (load-layer (run-file id "layer.safetensors"))
                                     (parse-integer (first rest))))
           t)
          (t (error "Usage: quil-ml train ID [options] | verify ID | quil ID BLOCK")))))

(defun main ()
  (request-full-precision)
  (sb-ext:disable-debugger)
  (uiop:quit (handler-case (if (command (uiop:command-line-arguments)) 0 1)
               (error (e) (format *error-output* "quil-ml: ~A~%" e) 1))))

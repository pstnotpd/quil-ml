;;;; quil-ml.asd

(asdf:defsystem #:quil-ml
  :description "Trainable quantum layers: trained on the Mac GPU with MLX, checked as circuits in Rigetti's QVM."
  :version "0.1.0"
  :license "Apache-2.0"
  :depends-on (#:sb-posix #:com.inuoe.jzon #:cl-quil #:qvm #:mlx)
  :serial t
  :components ((:file "package")    ; package, MLX precision
               (:file "cayley")     ; the layer
               (:file "circuit")    ; layer -> Quil, comparison with QVM
               (:file "train")      ; data, training loop
               (:file "runs")       ; run directories and status files
               (:file "main"))      ; commands
  :in-order-to ((asdf:test-op (asdf:test-op #:quil-ml/tests))))

(asdf:defsystem #:quil-ml/tests
  :license "Apache-2.0"
  :depends-on (#:quil-ml)
  :components ((:file "tests"))
  :perform (asdf:test-op (o c)
             (unless (uiop:symbol-call '#:quil-ml '#:run-tests) (error "quil-ml tests failed"))))

;;;; build.lisp -- build the standalone executable (use ./quil-ml.sh build)

(unless (find-package '#:ql)
  (load (merge-pathnames "quicklisp/setup.lisp" (user-homedir-pathname))))
(pushnew (make-pathname :name nil :type nil :defaults *load-truename*) asdf:*central-registry* :test #'equal)
(ql:quickload :quil-ml :silent t)
(sb-ext:save-lisp-and-die (make-pathname :name "quil-ml" :type "new" :defaults *load-truename*)
                          :executable t :toplevel (uiop:find-symbol* '#:main '#:quil-ml)
                          :save-runtime-options :accept-runtime-options)

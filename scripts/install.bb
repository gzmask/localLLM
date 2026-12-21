#!/usr/bin/env bb
;; Run from the repository root. Each step is independent and explicit.
(require '[babashka.fs :as fs]
         '[babashka.process :as process]
         '[cheshire.core :as json]
         '[clojure.string :as str])

(def root (str (fs/canonicalize ".")))
(def wheel "omlx-0.8.7-cp312-cp312-macosx_15_0_universal2.whl")
(def wheel-sha "f00d4d61cf995a8061d133d40c0ccc5e19b9ed0ebf36522d0ef053ee1f4be58c")
(def checkpoints
  {"seudonym/Muse-Glimmer-1.5-30B-QAD-INT4-MLX-4bit" "d9104ae7bbff869ab182e12ae97e244d275c18b5"
   "seudonym/Muse-Glimmer-1.5-30B-QAT-INT4-DFlash2-MLX-4bit" "dc2988fdaf882d71c08d2e9e3ec186c68cf1a207"})

;; These commands are synchronous. Avoid a redundant process-tree walk on exit.
(defn shell [& args]
  (let [[opts cmd] (if (map? (first args)) [(first args) (rest args)] [{} args])]
    (apply process/shell (assoc opts :shutdown nil) cmd)))

(defn runtime! []
  (fs/create-dirs "logs")
  (when-not (fs/exists? ".venv-omlx/bin/python")
    (shell "uv" "venv" "--python" "3.12" ".venv-omlx"))
  (let [path (str "logs/" wheel)]
    (when-not (fs/exists? path)
      (shell "curl" "-fsSL" "--retry" "3" "-o" path
             (str "https://github.com/jundot/omlx/releases/download/v0.8.7/" wheel)))
    (shell {:in (str wheel-sha "  " path "\n")} "shasum" "-a" "256" "-c" "-")
    (shell "uv" "pip" "install" "--python" ".venv-omlx/bin/python" path)
    (shell ".venv-omlx/bin/python" "-c"
           (str "from importlib.metadata import version; import mlx.core as mx; "
                "from omlx.custom_kernels import native_kernel_status; "
                "s=native_kernel_status(); print(s); "
                "assert mx.metal.is_available() and s and all(k['available'] for k in s.values()); "
                "assert [version(k) for k in ('omlx','mlx','mlx-vlm')]==['0.8.7','0.32.5','0.8.1']"))))

(defn weights! [download?]
  (doseq [[repo revision] checkpoints]
    (let [dir (str "models/omlx/" (fs/file-name repo))]
      (when download?
        (shell "uvx" "--from" "huggingface-hub" "hf" "download" repo
               "--revision" revision "--local-dir" dir "--exclude" "*.py"))
      ;; Verify the model card's manifest except for the unused converter.
      (let [manifest (->> (slurp (str dir "/SHA256SUMS"))
                          str/split-lines
                          (remove #(str/ends-with? % "  convert_glimmer15_mlx.py"))
                          (str/join "\n"))]
        (shell {:dir dir :in (str manifest "\n")} "shasum" "-a" "256" "-c" "-")))))

(defn register-pi! []
  (let [file (fs/path (fs/home) ".pi/agent/models.json")
        original (slurp (str file))
        data (json/parse-string original)
        current (get-in data ["providers" "omlx"])
        provider (get (json/parse-string (slurp "config/pi-omlx.json")) "omlx")]
    (cond
      (= current provider) (println "Glimmer is already registered")
      (or current (fs/sym-link? file) (not (map? (get data "providers"))))
      (throw (ex-info "Unexpected Pi config; merge config/pi-omlx.json manually" {}))
      :else
      (let [tmp (fs/create-temp-file {:dir (fs/parent file) :posix-file-permissions "rw-------"})
            updated (assoc-in data ["providers" "omlx"] provider)]
        (try
          (spit (str tmp) (str (json/generate-string updated {:pretty true}) "\n"))
          (when-not (= original (slurp (str file)))
            (throw (ex-info "Pi settings changed during registration" {})))
          (fs/copy file (str file ".bak-local-llm-" (System/currentTimeMillis)))
          (fs/move tmp file {:atomic-move true :replace-existing true})
          (finally (fs/delete-if-exists tmp)))))))

(defn service! []
  (let [label "com.personal.local-llm"
        domain (str "gui/" (str/trim (:out (shell {:out :string} "id" "-u"))))
        dest (str (fs/home) "/Library/LaunchAgents/" label ".plist")
        log (str root "/logs/supervisor.log")]
    (when (fs/exists? dest)
      (throw (ex-info "LaunchAgent already installed; use scripts/model.sh restart" {})))
    (fs/create-dirs "logs")
    (fs/create-dirs (fs/parent dest))
    (fs/copy (str "scripts/" label ".plist") dest)
    (try
      (doseq [[field value] {"WorkingDirectory" root "StandardOutPath" log "StandardErrorPath" log}]
        (shell "plutil" "-replace" field "-string" value dest))
      (shell "plutil" "-lint" dest)
      (shell "scripts/model.sh" "stop")
      (shell "launchctl" "bootstrap" domain dest)
      (catch Exception e
        (fs/delete-if-exists dest)
        (throw e)))))

(when-not (fs/exists? "config/omlx/model_settings.json")
  (throw (ex-info "Run this installer from the local-llm repository root" {})))

(case (first *command-line-args*)
  "runtime" (runtime!)
  "weights" (weights! true)
  "verify" (weights! false)
  "pi" (register-pi!)
  "service" (service!)
  (println "Usage: bb scripts/install.bb runtime|weights|verify|pi|service"))

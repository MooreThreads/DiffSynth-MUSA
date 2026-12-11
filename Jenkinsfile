// Jenkinsfile — internal MUSA accuracy-guard pipeline.
//
// DESIGN CONTRACT (public/open-source safe):
//   This file is committed to the public repository and contains NO internal
//   image tags, registry hosts, IP addresses, SSH users, or host mount paths.
//   Those values live in .ci/s5000.env (GitLab-only, force-added, never on
//   GitHub) and are sourced by this pipeline at runtime. Container paths are
//   the neutral /workspace/... names, also hardcoded in the test scripts.
//   The only credential reference below is a Jenkins credential ID (a name,
//   not a secret); the token itself is injected by Jenkins at runtime and
//   never appears in this file.

def runInCiContainer(String image, String runArgs) {
    docker.image(image).inside(runArgs) {
        sh '''
            if [ -z "${BASH_VERSION:-}" ]; then exec bash -euxo pipefail "$0" "$@"; fi
set -euo pipefail
            git config --global --add safe.directory "*"
            # torch 2.13 auto-loads device backends; torch_musa has no
            # _autoload hook, so disable autoload before importing torch.
            export TORCH_DEVICE_BACKEND_AUTOLOAD=0
            python -c "import torch; print(f'torch={torch.__version__}')"
            # A wrong host path makes `docker -v` auto-create an EMPTY dir.
            # Assert each container mount target is non-empty so a bad host
            # source fails loudly instead of silently training on no data.
            for d in /workspace/datasets /workspace/models; do
                test -d "$d" || { echo "mount path is not a directory: $d" >&2; exit 1; }
                test -n "$(ls -A "$d" 2>/dev/null)" || { echo "mount path is empty (host source wrong?): $d" >&2; exit 1; }
            done
        '''
        // run_ci.sh runs lint -> unit tests -> the two training guards and
        // compares loss.csv against the committed golden files.
        sh '''
            if [ -z "${BASH_VERSION:-}" ]; then exec bash -euxo pipefail "$0" "$@"; fi
set -euo pipefail
            bash scripts/run_ci.sh
        '''
    }
}

@NonCPS
def parseGuardReport(String txt) {
    // Pure-Groovy parse (no CPS steps inside). Keep ONLY primitives so the
    // returned map is serializable and never trips Jenkins' CPS state checks.
    def o = new groovy.json.JsonSlurper().parseText(txt)
    return [ mean_rel_err: (o.mean_rel_err as double),
             tol: (o.tol as double),
             pass: (o.pass as boolean) ]
}

@NonCPS
def String renderGuardComment(boolean failed, Map t2i, Map t2v, String consoleUrl, String artifactUrl) {
    // Pure Groovy string building (@NonCPS, no steps). Avoids StringBuilder/`<<`
    // which the Jenkins script-security sandbox rejects (leftShift). Only `+`.
    def header
    if (failed) {
        header = "CI accuracy guard FAILED — a loss regression was detected.\n\n"
    } else {
        header = "CI accuracy guard PASSED — no observable training regression.\n\n"
    }
    def t2iRow
    if (t2i == null) {
        t2iRow = "| T2I-14B | — | — | SKIPPED |\n"
    } else {
        t2iRow = "| T2I-14B | " + String.format('%.4f%%', t2i.mean_rel_err * 100) + " | " + String.format('%.2f%%', t2i.tol * 100) + " | " + (t2i.pass ? "PASS" : "FAIL") + " |\n"
    }
    def t2vRow
    if (t2v == null) {
        t2vRow = "| T2V-14B | — | — | SKIPPED |\n"
    } else {
        t2vRow = "| T2V-14B | " + String.format('%.4f%%', t2v.mean_rel_err * 100) + " | " + String.format('%.2f%%', t2v.tol * 100) + " | " + (t2v.pass ? "PASS" : "FAIL") + " |\n"
    }
    def tail
    if (failed) {
        tail = "A guard exceeded its tolerance. Inspect recent changes; loss curves and guard_report.json are archived below.\n\n"
    } else {
        tail = ""
    }
    return header + "| Guard | mean_rel_err | tol | Result |\n|---|---|---|---|\n" + t2iRow + t2vRow + "\n" + tail + "Full training logs / stack traces / guard artifacts: " + consoleUrl + "\n" + "Artifact directory: " + artifactUrl + "\n"
}

def String buildGuardSummary(boolean failed) {
    def base = env.BUILD_URL ?: ''
    if (base && !base.endsWith('/')) { base += '/' }
    def consoleUrl = base + 'console'
    def artifactUrl = base + 'artifact/.ci_output/'

    def t2i = null
    def t2v = null
    if (fileExists('.ci_output/t2i_14b/guard_report.json')) {
        t2i = parseGuardReport(readFile(file: '.ci_output/t2i_14b/guard_report.json'))
    }
    if (fileExists('.ci_output/t2v_14b_wan21/guard_report.json')) {
        t2v = parseGuardReport(readFile(file: '.ci_output/t2v_14b_wan21/guard_report.json'))
    }
    return renderGuardComment(failed, t2i, t2v, consoleUrl, artifactUrl)
}

// Publish the build result back to GitLab as a commit status. Without this,
// the MR widget waits forever for a status that never arrives. Uses the
// dedicated project access token credential (Secret text); the token value is
// injected by Jenkins and never appears here. Host/project are derived from
// GIT_URL so this file stays free of internal hosts and project IDs.
def publishGitLabStatus(String state, String description) {
    def gitUrl = env.GIT_URL ?: ''
    def sha = env.GIT_COMMIT ?: ''
    if (!gitUrl || !sha) {
        echo "Skip GitLab commit status: GIT_URL or GIT_COMMIT unavailable"
        return
    }
    def host = gitUrl.replaceFirst('^https?://', '').split('/')[0]
    def proj = gitUrl.replaceFirst('^https?://[^/]+/', '').replaceFirst('\\.git$', '')
    // GitLab accepts a URL-encoded path as :id; only "/" needs escaping here.
    def encodedProj = proj.replace('/', '%2F')
    def targetUrl = (env.BUILD_URL ?: '') + 'console'
    withCredentials([string(
        credentialsId: 'diffsynth-gitlab-status',
        variable: 'GL_TOKEN'
    )]) {
        withEnv([
            "GL_HOST=${host}",
            "GL_PROJECT=${encodedProj}",
            "GL_SHA=${sha}",
            "GL_STATE=${state}",
            "GL_DESC=${description}",
            "GL_TARGET_URL=${targetUrl}"
        ]) {
            sh '''
                if [ -z "${BASH_VERSION:-}" ]; then exec bash -euxo pipefail "$0" "$@"; fi
set -euo pipefail
                http=$(curl -sS -o /tmp/gl_status_resp.txt -w '%{http_code}' -X POST -H "PRIVATE-TOKEN: ${GL_TOKEN}" --data-urlencode "state=${GL_STATE}" --data-urlencode "name=jenkins/s5000-guard" --data-urlencode "target_url=${GL_TARGET_URL}" --data-urlencode "description=${GL_DESC}" "https://${GL_HOST}/api/v4/projects/${GL_PROJECT}/statuses/${GL_SHA}" || echo 000)
                echo "GitLab commit status API HTTP ${http}"
                cat /tmp/gl_status_resp.txt || true
                case "$http" in
                  200|201) echo "GitLab commit status published: ${GL_STATE}" ;;
                  *) echo "WARNING: GitLab commit status publish failed (HTTP ${http}); verify token scope" >&2 ;;
                esac
            '''
        }
    }
}

pipeline {
    agent none

    options {
        timestamps()
        // No gitLabConnection(): commit status is published through the GitLab
        // REST API by publishGitLabStatus(), using a folder-scoped credential.
        // A webhook only triggers builds; it does not report results back.
    }

    environment {
        // Accuracy-guard tolerance (mean relative error). Golden regenerated on
        // CUDA (r202) with the mini config (batch1/ga1/256x256/100steps).
        GUARD_TOL = '0.01'
        // torch 2.13 + torch_musa: disable backend autoload so `import torch`
        // works on the CI image. Applied to every container process.
        TORCH_DEVICE_BACKEND_AUTOLOAD = '0'
    }

    stages {
        stage('S5000 training accuracy guard') {
            agent {
                // Jenkins agent label (not sensitive: a node selector, no host/IP).
                label 's5000-training-framework'
            }
            steps {
                timeout(time: 240, unit: 'MINUTES') {
                    script {
                        // .ci/s5000.env is GitLab-only (gitignored, force-added).
                        // Source it on the agent shell to get the internal image
                        // tag and host mount sources. Public forks lack .ci/ and
                        // fail fast here with an actionable message.
                        def cfg = sh(
                            script: '''
                                set -eu
                                test -r .ci/s5000.env || { echo "Missing .ci/s5000.env (force-add it to the internal GitLab)" >&2; exit 1; }
                                set -a
                                . ./.ci/s5000.env
                                set +a
                                printf "%s\\n%s\\n%s\\n" "$CI_IMAGE" "$CI_HOST_DATASET_ROOT" "$CI_HOST_MODEL_ROOT"
                            ''',
                            returnStdout: true
                        ).trim().split('\\n')
                        def image = cfg[0].trim()
                        def hostDataset = cfg[1].trim()
                        def hostModel = cfg[2].trim()
                        if (image.isEmpty() || image.startsWith('<') || image.startsWith('/path/to')) {
                            error('CI_IMAGE in .ci/s5000.env is empty/placeholder.')
                        }
                        if (hostDataset.isEmpty() || hostModel.isEmpty()) {
                            error('.ci/s5000.env must define CI_HOST_DATASET_ROOT and CI_HOST_MODEL_ROOT.')
                        }

                        // Validate host sources before Docker can auto-create an
                        // empty directory for a misspelled bind-mount source.
                        withEnv(["CI_HOST_DATASET_ROOT=${hostDataset}", "CI_HOST_MODEL_ROOT=${hostModel}"]) {
                            sh '''
                                set -eu
                                for root in "$CI_HOST_DATASET_ROOT" "$CI_HOST_MODEL_ROOT"; do
                                    if ! test -d "$root" || ! test -n "$(ls -A "$root" 2>/dev/null)"; then
                                        echo "CI host mount source is missing or empty: $root" >&2
                                        exit 1
                                    fi
                                done
                            '''
                        }

                        // Host sources -> neutral container targets. The test
                        // scripts already default their CI_* paths to these
                        // /workspace locations, so no -e CI_* injection is needed.
                        def runArgs = '--network=host ' +
                            '--user root ' +
                            '--privileged ' +
                            '--shm-size 20G ' +
                            '--pid=host ' +
                            '-e MTHREADS_VISIBLE_DEVICES=all ' +
                            '-e MUSA_VISIBLE_DEVICES=all ' +
                            "-e TORCH_DEVICE_BACKEND_AUTOLOAD=0 " +
                            "-v ${hostDataset}:/workspace/datasets:ro " +
                            "-v ${hostModel}:/workspace/models:ro "

                        echo "Using CI image: ${image}"
                        echo "Mounts (ro): ${hostDataset} -> /workspace/datasets, ${hostModel} -> /workspace/models"
                        runInCiContainer(image, runArgs)
                    }
                }
            }
            post {
                always {
                    archiveArtifacts artifacts: '.ci_output/**', allowEmptyArchive: true, fingerprint: true
                }
                success {
                    echo buildGuardSummary(false)
                }
                failure {
                    echo buildGuardSummary(true)
                }
            }
        }
    }

    // Pipeline-level post so the GitLab MR status is resolved even when the
    // build fails before the guard stage (checkout, agent allocation, etc.).
    post {
        success {
            node('s5000-training-framework') {
                publishGitLabStatus('success', 'S5000 accuracy guard passed')
            }
        }
        failure {
            node('s5000-training-framework') {
                publishGitLabStatus('failed', 'S5000 accuracy guard failed - see console')
            }
        }
    }
}

def String readCiImage(String configPath) {
    def line = readFile(file: configPath).readLines().find { it.trim().startsWith('CI_IMAGE=') }
    if (line == null) {
        error("Missing CI_IMAGE in ${configPath}")
    }
    def image = line.substring(line.indexOf('=') + 1).trim()
    if ((image.startsWith('"') && image.endsWith('"')) || (image.startsWith("'") && image.endsWith("'"))) {
        image = image.substring(1, image.length() - 1)
    }
    if (image.isEmpty()) {
        error("Empty CI_IMAGE in ${configPath}")
    }
    return image
}

def runInCiContainer(String image, String runArgs) {
    docker.image(image).inside(runArgs) {
        sh '''
            if [ -z "${BASH_VERSION:-}" ]; then exec bash -euxo pipefail "$0" "$@"; fi
set -euo pipefail
            git config --global --add safe.directory "*"
            test -x /.venv/bin/python
            /.venv/bin/python -c "import torch, torch_musa; print(f'torch={torch.__version__}, torch_musa={torch_musa.__version__}')"
            test -d /path/to/datasets
            test -d /path/to/models
        '''

        gitlabCommitStatus(name: "CI") {
            sh '''
                if [ -z "${BASH_VERSION:-}" ]; then exec bash -euxo pipefail "$0" "$@"; fi
set -euo pipefail
                bash scripts/run_ci.sh
            '''
        }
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
        header = "⚠️ **CI 精度守卫未通过** —— 合并已被 `Pipelines must succeed` 拦截。\n\n"
    } else {
        header = "✅ **CI 精度守卫通过** —— 训练代码未出现可观测的精度回归。\n\n"
    }
    def t2iRow
    if (t2i == null) {
        t2iRow = "| T2I-14B | — | — | ⏭️ 未运行 |\n"
    } else {
        t2iRow = "| T2I-14B | " + String.format('%.4f%%', t2i.mean_rel_err * 100) + " | " + String.format('%.2f%%', t2i.tol * 100) + " | " + (t2i.pass ? "✅ PASS" : "❌ FAIL") + " |\n"
    }
    def t2vRow
    if (t2v == null) {
        t2vRow = "| T2V-14B | — | — | ⏭️ 未运行 |\n"
    } else {
        t2vRow = "| T2V-14B | " + String.format('%.4f%%', t2v.mean_rel_err * 100) + " | " + String.format('%.2f%%', t2v.tol * 100) + " | " + (t2v.pass ? "✅ PASS" : "❌ FAIL") + " |\n"
    }
    def tail
    if (failed) {
        tail = "未达标的守卫其平均相对误差已超过容差，请排查近期改动；loss 曲线与完整 `guard_report.json` 见下方 Jenkins 产物。\n\n"
    } else {
        tail = ""
    }
    return header + "| 守卫 | mean_rel_err | tol | 结果 |\n|---|---|---|---|\n" + t2iRow + t2vRow + "\n" + tail + "📋 **完整训练日志 / 错误堆栈 / guard 产物请进入 Jenkins 控制台：**\n" + consoleUrl + "\n" + "（产物归档目录： " + artifactUrl + " ）\n"
}

def String buildGuardComment(boolean failed) {
    // Read each report as a plain String first (that's the step) and parse it in
    // the @NonCPS helper, then render in @NonCPS: no non-serializable object and
    // no sandbox-rejected operator is held/called across a CPS step boundary.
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

pipeline {
    agent none

    options {
        gitLabConnection('<GITLAB_CONNECTION>')
        timestamps()
    }

    environment {
        // Accuracy-guard tolerance (mean relative error). Set to 1% now that a fresh golden
        // baseline has been regenerated on CUDA (r202) with the reduced mini config
        // (batch1/ga1/256x256/100steps); measured T2I mean_rel_err is ~0.90% under this golden.
        GUARD_TOL = '0.01'
        DOCKER_RUN_ARGS = '--network=host ' +
            '--user root ' +
            '--privileged ' +
            '--shm-size 20G ' +
            '--pid=host ' +
            '-e MTHREADS_VISIBLE_DEVICES=all ' +
            '-e MUSA_VISIBLE_DEVICES=all ' +
            '-v /path/to/datasets:/path/to/datasets:ro ' +
            '-v /path/to/models:/path/to/models:ro ' +
            '-v /path/to/internal_share:/path/to/internal_share:ro '
    }

    stages {
        stage('S5000 training accuracy guard') {
            agent {
                label 's5000-training-framework'
            }
            steps {
                timeout(time: 240, unit: 'MINUTES') {
                    script {
                        // docker.image(...).inside(...) creates one disposable job container.
                        // Jenkins binds the checked-out workspace automatically; training output stays
                        // under .ci_output in that workspace and is archived in post.
                        def ciImage = readCiImage('ci/s5000.env')
                        echo "Using CI image: ${ciImage}"
                        runInCiContainer(ciImage, "${DOCKER_RUN_ARGS}")
                    }
                }
            }
            post {
                always {
                    archiveArtifacts artifacts: '.ci_output/**', allowEmptyArchive: true, fingerprint: true
                }
                success {
                    script {
                        // Best-effort MR comment with the guard numbers; never let a
                        // comment-posting hiccup fail the build or the merge gate.
                        try {
                            addGitLabMRComment comment: buildGuardComment(false)
                        } catch (e) {
                            echo "WARN: could not post CI pass summary to MR: ${e}"
                        }
                    }
                }
                failure {
                    script {
                        try {
                            addGitLabMRComment comment: buildGuardComment(true)
                        } catch (e) {
                            echo "WARN: could not post CI fail summary to MR: ${e}"
                        }
                    }
                }
            }
        }
    }

    post {
        unstable {
            script {
                currentBuild.result = 'FAILURE'
                error('Build marked as FAILURE due to instability.')
            }
        }
        failure {
            updateGitlabCommitStatus name: '05-final', state: 'failed'
        }
        success {
            updateGitlabCommitStatus name: '05-final', state: 'success'
        }
        aborted {
            updateGitlabCommitStatus name: '05-final', state: 'canceled'
        }
    }
}

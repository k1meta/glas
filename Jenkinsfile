// The same steps as .github/workflows/ci.yml: lint, test, then build the image and check
// that it starts and answers /health. Needs an agent with Docker.
pipeline {
    agent none
    options { timeout(time: 20, unit: 'MINUTES') }
    stages {
        stage('Check') {
            agent { docker { image 'ghcr.io/astral-sh/uv:0.13-python3.12-bookworm-slim' } }
            environment {
                // The workspace is shared; keep uv's cache and venv inside it.
                UV_CACHE_DIR = "${WORKSPACE}/.uv-cache"
                HOME = "${WORKSPACE}"
            }
            steps {
                sh 'uv sync --locked'
                sh 'uv run ruff check .'
                sh 'uv run ruff format --check .'
                sh 'uv run pytest'
            }
        }
        stage('Docker') {
            agent any
            steps {
                sh "docker build -t glas:${BUILD_NUMBER} ."
                sh """
                    docker run -d --name glas-${BUILD_NUMBER} -p 8000 glas:${BUILD_NUMBER}
                    port=\$(docker port glas-${BUILD_NUMBER} 8000 | head -n1 | cut -d: -f2)
                    for i in \$(seq 1 20); do
                        curl -fsS localhost:\$port/health && exit 0
                        sleep 1
                    done
                    docker logs glas-${BUILD_NUMBER}
                    exit 1
                """
            }
            post {
                always { sh "docker rm -f glas-${BUILD_NUMBER} || true" }
            }
        }
    }
}

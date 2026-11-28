#!/usr/bin/env bash
# Despliega el microservicio en AWS Lambda durante un tiempo limitado y
# programa su apagado automático.
#
#   SUPABASE_URL=... SUPABASE_KEY=... deploy/aws/lambda.sh
#
# Serverless: Lambda sólo cobra mientras analiza una foto (unos 5 s). Con el
# uso de unas pruebas entra en la capa gratuita, y sin ella serían céntimos.
#
# Apagado: al terminar, una tarea de EventBridge Scheduler pone la
# concurrencia de la función a 0 cuando se cumplen HOURS_ALIVE horas (24 por
# omisión) desde que la versión nueva empezó a responder. Desde ese momento
# la URL deja de atender (HTTP 429) y no se puede ejecutar ni cobrar nada. La
# función, su URL y la imagen se conservan: volver a ejecutar este script la
# reactiva con la MISMA URL, así que la app no necesita un APK nuevo.
#
# Si el apagado ya está programado y no ha llegado, se respeta la hora fijada
# (una actualización de código no alarga el plazo). RESET_DEADLINE=1 lo
# reinicia a HOURS_ALIVE horas desde ahora.
#
# Apagar antes de tiempo:
#   aws lambda put-function-concurrency --function-name ai-cylinder-service \
#     --reserved-concurrent-executions 0
#
# Guía completa: docs/DESPLIEGUE_AWS.md
set -euo pipefail
cd "$(dirname "$0")/../.."

REGION="${AWS_REGION:-us-east-1}"
FUNCTION="${FUNCTION_NAME:-ai-cylinder-service}"
REPO="${ECR_REPOSITORY:-ai-cylinder-service}"
MEMORY="${LAMBDA_MEMORY:-3008}"   # la CPU de Lambda crece con la memoria: ~1,7 vCPU
HOURS="${HOURS_ALIVE:-24}"
EXEC_ROLE="ai-cylinder-lambda"
SCHEDULER_ROLE="ai-cylinder-scheduler"
SCHEDULE="${FUNCTION}-apagado"
LOG_GROUP="/aws/lambda/${FUNCTION}"
export AWS_PAGER="" AWS_REGION="$REGION"

step() { printf '\n==> %s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

for f in models/detector.onnx models/detector.classes.json datasets/catalog.json; do
  [[ -f "$f" ]] || fail "falta $f (no está en git; ver docs/DESPLIEGUE_AWS.md)"
done
if [[ -z "${SUPABASE_URL:-}" || -z "${SUPABASE_KEY:-}" ]]; then
  echo "Aviso: sin SUPABASE_URL y SUPABASE_KEY el servicio sólo conocerá el"
  echo "catálogo estático y no verá los cilindros que se den de alta en la app."
fi

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
REGISTRY="${ACCOUNT}.dkr.ecr.${REGION}.amazonaws.com"
FUNCTION_ARN="arn:aws:lambda:${REGION}:${ACCOUNT}:function:${FUNCTION}"
DIRTY="$(git diff --quiet HEAD -- app Dockerfile requirements datasets/catalog.json || echo -dirty)"
TAG="$(git rev-parse --short HEAD)${DIRTY}-lambda-$(date +%Y%m%d%H%M%S)"
IMAGE="${REGISTRY}/${REPO}:${TAG}"

step "Repositorio ECR ${REPO}"
if ! aws ecr describe-repositories --repository-names "$REPO" >/dev/null 2>&1; then
  aws ecr create-repository --repository-name "$REPO" \
    --image-tag-mutability IMMUTABLE \
    --image-scanning-configuration scanOnPush=true >/dev/null
fi
aws ecr put-lifecycle-policy --repository-name "$REPO" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"description":"conservar 10","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":10},"action":{"type":"expire"}}]}' \
  >/dev/null

step "Imagen ${TAG}"
# Lambda no acepta índices OCI multiplataforma: sin provenance ni sbom, el
# resultado es un manifiesto de imagen simple.
docker build --platform linux/arm64 --provenance=false --sbom=false --target lambda -t "$IMAGE" .

# Sin `docker login`: en macOS guarda el token en el llavero y falla si ya hay
# uno anterior de otro programa. Un credential helper temporal entrega el
# token de ECR sólo a este registro y se borra al terminar.
DOCKER_HOST="${DOCKER_HOST:-$(docker context inspect --format '{{.Endpoints.docker.Host}}')}"
export DOCKER_HOST
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
ECR_TOKEN="$(aws ecr get-login-password)"
cat >"${WORK}/docker-credential-ecrdeploy" <<HELPER
#!/bin/sh
cat >/dev/null
printf '{"ServerURL":"%s","Username":"AWS","Secret":"%s"}' "${REGISTRY}" "${ECR_TOKEN}"
HELPER
chmod 700 "${WORK}/docker-credential-ecrdeploy"
printf '{"credHelpers":{"%s":"ecrdeploy"}}' "$REGISTRY" >"${WORK}/config.json"
PATH="${WORK}:${PATH}" DOCKER_CONFIG="$WORK" docker push "$IMAGE"
unset ECR_TOKEN

MEDIA_TYPE="$(aws ecr describe-images --repository-name "$REPO" --image-ids imageTag="$TAG" \
  --query 'imageDetails[0].imageManifestMediaType' --output text)"
[[ "$MEDIA_TYPE" != *index* && "$MEDIA_TYPE" != *list* ]] \
  || fail "ECR recibió un índice multiplataforma (${MEDIA_TYPE}); Lambda no lo acepta"

ensure_role() {  # nombre, servicio de confianza
  if aws iam get-role --role-name "$1" >/dev/null 2>&1; then return 1; fi
  echo "  creando el rol $1"
  aws iam create-role --role-name "$1" >/dev/null --assume-role-policy-document \
    "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Principal\":{\"Service\":\"$2\"},\"Action\":\"sts:AssumeRole\"}]}"
}
step "Roles de IAM"
CREATED=0
if ensure_role "$EXEC_ROLE" lambda.amazonaws.com; then
  aws iam attach-role-policy --role-name "$EXEC_ROLE" \
    --policy-arn arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole
  CREATED=1
fi
if ensure_role "$SCHEDULER_ROLE" scheduler.amazonaws.com; then CREATED=1; fi
# El planificador sólo puede cambiar la concurrencia de esta función.
aws iam put-role-policy --role-name "$SCHEDULER_ROLE" --policy-name apagar-funcion \
  --policy-document "{\"Version\":\"2012-10-17\",\"Statement\":[{\"Effect\":\"Allow\",\"Action\":\"lambda:PutFunctionConcurrency\",\"Resource\":\"${FUNCTION_ARN}\"}]}"
if [[ "$CREATED" == 1 ]]; then
  echo "  esperando a que IAM propague los roles nuevos"
  sleep 15
fi

step "Logs ${LOG_GROUP} (7 días)"
aws logs create-log-group --log-group-name "$LOG_GROUP" 2>/dev/null || true
aws logs put-retention-policy --log-group-name "$LOG_GROUP" --retention-in-days 7

step "Función ${FUNCTION}"
TAG="$TAG" SUPABASE_URL="${SUPABASE_URL:-}" SUPABASE_KEY="${SUPABASE_KEY:-}" python3 - "${WORK}/env.json" <<'PY'
import json, os, sys
variables = {"AI_BUILD_ID": os.environ["TAG"]}
if os.environ.get("SUPABASE_URL") and os.environ.get("SUPABASE_KEY"):
    variables["AI_SUPABASE_URL"] = os.environ["SUPABASE_URL"]
    variables["AI_SUPABASE_KEY"] = os.environ["SUPABASE_KEY"]
json.dump({"Variables": variables}, open(sys.argv[1], "w"))
PY
if aws lambda get-function --function-name "$FUNCTION" >/dev/null 2>&1; then
  echo "  actualizando"
  aws lambda update-function-code --function-name "$FUNCTION" --image-uri "$IMAGE" >/dev/null
  aws lambda wait function-updated-v2 --function-name "$FUNCTION"
  aws lambda update-function-configuration --function-name "$FUNCTION" \
    --memory-size "$MEMORY" --timeout 60 --environment "file://${WORK}/env.json" >/dev/null
  aws lambda wait function-updated-v2 --function-name "$FUNCTION"
else
  echo "  creando (la primera vez Lambda prepara la imagen: unos minutos)"
  for attempt in 1 2 3 4 5 6; do
    if aws lambda create-function --function-name "$FUNCTION" --package-type Image \
        --code "ImageUri=${IMAGE}" --role "arn:aws:iam::${ACCOUNT}:role/${EXEC_ROLE}" \
        --architectures arm64 --memory-size "$MEMORY" --timeout 60 \
        --environment "file://${WORK}/env.json" >/dev/null 2>"${WORK}/err"; then
      break
    fi
    grep -q "cannot be assumed" "${WORK}/err" || { cat "${WORK}/err" >&2; exit 1; }
    [[ "$attempt" == 6 ]] && { cat "${WORK}/err" >&2; exit 1; }
    sleep 10  # el rol recién creado aún no se ha propagado
  done
  aws lambda wait function-active-v2 --function-name "$FUNCTION"
fi
# Reactiva la función si un apagado anterior la dejó con concurrencia 0.
aws lambda delete-function-concurrency --function-name "$FUNCTION" 2>/dev/null || true

step "URL pública (HTTPS)"
URL="$(aws lambda get-function-url-config --function-name "$FUNCTION" \
  --query FunctionUrl --output text 2>/dev/null || true)"
if [[ -z "$URL" || "$URL" == "None" ]]; then
  URL="$(aws lambda create-function-url-config --function-name "$FUNCTION" \
    --auth-type NONE --query FunctionUrl --output text)"
  # Una URL pública necesita los dos permisos; el segundo sólo vale a través
  # de la URL, no para invocar la función por otras vías.
  aws lambda add-permission --function-name "$FUNCTION" --statement-id url-publica \
    --action lambda:InvokeFunctionUrl --principal '*' --function-url-auth-type NONE >/dev/null
  aws lambda add-permission --function-name "$FUNCTION" --statement-id invocar-via-url \
    --action lambda:InvokeFunction --principal '*' --invoked-via-function-url >/dev/null
fi
URL="${URL%/}"
echo "  ${URL}"

step "Esperando a que responda la versión nueva"
LIVE=0
for _ in $(seq 1 60); do
  if curl -fsS --max-time 60 "${URL}/api/v1/version" 2>/dev/null \
      | grep -q "\"build_id\":\"${TAG}\""; then
    LIVE=1
    break
  fi
  sleep 5
done
[[ "$LIVE" == 1 ]] || fail "la versión ${TAG} no respondió en ${URL}; revise: aws logs tail ${LOG_GROUP} --since 15m"

step "Apagado automático"
EXISTING="$(aws scheduler get-schedule --name "$SCHEDULE" \
  --query ScheduleExpression --output text 2>/dev/null || true)"
DEADLINE="$(EXISTING="$EXISTING" HOURS="$HOURS" RESET="${RESET_DEADLINE:-0}" python3 <<'PY'
import datetime as dt, os, re
now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
m = re.fullmatch(r"at\((.+)\)", os.environ["EXISTING"] or "")
if m and os.environ["RESET"] != "1":
    existing = dt.datetime.fromisoformat(m.group(1)).replace(tzinfo=dt.timezone.utc)
    if existing > now:
        print(existing.strftime("%Y-%m-%dT%H:%M:%S"))
        raise SystemExit
print((now + dt.timedelta(hours=float(os.environ["HOURS"]))).strftime("%Y-%m-%dT%H:%M:%S"))
PY
)"
aws scheduler delete-schedule --name "$SCHEDULE" 2>/dev/null || true
aws scheduler create-schedule --name "$SCHEDULE" \
  --schedule-expression "at(${DEADLINE})" --schedule-expression-timezone UTC \
  --flexible-time-window Mode=OFF --action-after-completion DELETE \
  --target "{\"Arn\":\"arn:aws:scheduler:::aws-sdk:lambda:putFunctionConcurrency\",\"RoleArn\":\"arn:aws:iam::${ACCOUNT}:role/${SCHEDULER_ROLE}\",\"Input\":\"{\\\"FunctionName\\\":\\\"${FUNCTION}\\\",\\\"ReservedConcurrentExecutions\\\":0}\"}" \
  >/dev/null

LIMA="$(DEADLINE="$DEADLINE" python3 -c 'import datetime as d,os; t=d.datetime.fromisoformat(os.environ["DEADLINE"]).replace(tzinfo=d.timezone.utc); print((t-d.timedelta(hours=5)).strftime("%d/%m/%Y %H:%M:%S"))')"
printf '\nListo.\n  URL:     %s\n  Imagen:  %s\n  Apagado: %s (hora de Lima, UTC-5)\n\n' "$URL" "$IMAGE" "$LIMA"
curl -fsS --max-time 30 "${URL}/api/v1/ready" || true
echo

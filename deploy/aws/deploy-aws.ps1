# One-command AWS ECR + App Runner deployment script (PowerShell)
param(
    [string]$Region = "us-east-1",
    [string]$RepoName = "streamshield-moderator",
    [string]$ServiceName = "streamshield-live"
)

$ErrorActionPreference = "Stop"
$AccountId = (aws sts get-caller-identity --query Account --output text)
$EcrUri = "$AccountId.dkr.ecr.$Region.amazonaws.com/${RepoName}:latest"

Write-Host "1. Creating ECR repository if needed..."
aws ecr describe-repositories --repository-names $RepoName --region $Region 2>$null
if ($LASTEXITCODE -ne 0) {
    aws ecr create-repository --repository-name $RepoName --region $Region | Out-Null
}

Write-Host "2. Authenticating Docker to ECR and pushing image..."
aws ecr get-login-password --region $Region | docker login --username AWS --password-stdin "$AccountId.dkr.ecr.$Region.amazonaws.com"
docker build -t $RepoName .
docker tag "${RepoName}:latest" $EcrUri
docker push $EcrUri

Write-Host "3. Image pushed to $EcrUri"
Write-Host "Next: Deploy via AWS App Runner console or CloudFormation template deploy/aws/ecs-fargate.yaml."

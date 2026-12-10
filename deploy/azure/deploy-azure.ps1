# One-command Azure Container Apps deployment script (PowerShell)
param(
    [string]$ResourceGroup = "rg-streamshield-prod",
    [string]$Location = "eastus",
    [string]$AcrName = "acrstreamshield2026",
    [string]$AppName = "streamshield-moderator"
)

$ErrorActionPreference = "Stop"

Write-Host "1. Creating Resource Group & Azure Container Registry..."
az group create --name $ResourceGroup --location $Location | Out-Null
az acr create --resource-group $ResourceGroup --name $AcrName --sku Basic --admin-enabled true | Out-Null

Write-Host "2. Building container image remotely in Azure (no local Docker required!)..."
az acr build --registry $AcrName --image "${AppName}:latest" .

$ImageUri = "$AcrName.azurecr.io/${AppName}:latest"

Write-Host "3. Deploying Azure Container App with WebSocket & HTTPS ingress..."
az containerapp up `
  --name $AppName `
  --resource-group $ResourceGroup `
  --location $Location `
  --image $ImageUri `
  --target-port 8000 `
  --ingress external `
  --registry-server "$AcrName.azurecr.io"

Write-Host "Deployment complete! Visit the FQDN printed above."

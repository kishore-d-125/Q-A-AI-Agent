# =======================
# 🤖 AUTO FULL SETUP + RUN SCRIPT
# LangGraph RAG Agent - Full Automation
# =======================

Write-Host "`n🚀 Starting Full Setup & Execution of LangGraph RAG Agent..." -ForegroundColor Cyan

# 1️⃣ Go to project folder
cd "C:\GEN AI INTERN"

# 2️⃣ Ensure Python exists
if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
    Write-Host "❌ Python not found! Please install Python 3.10+ from https://www.python.org/downloads/ (Add to PATH)" -ForegroundColor Red
    exit
}
Write-Host "✅ Python found:"; py --version

# 3️⃣ Create virtual environment if not exists
if (-Not (Test-Path ".venv")) {
    py -m venv .venv
    Write-Host "✅ Virtual environment created successfully." -ForegroundColor Green
}

# 4️⃣ Activate virtual environment
.venv\Scripts\activate
Write-Host "🧠 Virtual environment activated." -ForegroundColor Yellow

# 5️⃣ Install dependencies
Write-Host "📦 Installing project dependencies (this may take a few minutes)..." -ForegroundColor Cyan
pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "❌ Failed to install dependencies. Please check requirements.txt" -ForegroundColor Red
    exit
}
Write-Host "✅ Dependencies installed successfully." -ForegroundColor Green

# 6️⃣ Set OpenAI API key
# ⚠️ IMPORTANT: Set your OpenAI API key here or as an environment variable
if (-not $env:OPENAI_API_KEY) {
    Write-Host "⚠️  OpenAI API Key not found in environment variables." -ForegroundColor Yellow
    Write-Host "Please set your API key:" -ForegroundColor Yellow
    Write-Host "   Option 1: Set environment variable: `$env:OPENAI_API_KEY='your-key-here'" -ForegroundColor Cyan
    Write-Host "   Option 2: Edit this script and uncomment the line below:" -ForegroundColor Cyan
    Write-Host ""
    # Uncomment and add your key here:
    # $env:OPENAI_API_KEY = "your-api-key-here"
    
    $tempKey = Read-Host "Enter your OpenAI API key (or press Enter to skip)" -AsSecureString
    if ($tempKey.Length -gt 0) {
        $BSTR = [System.Runtime.InteropServices.Marshal]::SecureStringToBSTR($tempKey)
        $env:OPENAI_API_KEY = [System.Runtime.InteropServices.Marshal]::PtrToStringAuto($BSTR)
    }
}

if (-not $env:OPENAI_API_KEY.StartsWith("sk-")) {
    Write-Host "❌ OpenAI API Key missing or invalid. Please edit this script and paste your valid key." -ForegroundColor Red
    exit
}

Write-Host "🔑 API key configured successfully." -ForegroundColor Green

# 7️⃣ Run the RAG Agent to produce the result
Write-Host "`n⚙️ Running RAG Agent workflow now..." -ForegroundColor Cyan
Write-Host "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━" -ForegroundColor DarkGray

try {
    $result = py rag_agent.py "What are the benefits of renewable energy?" 2>&1 | Out-String
    
    # 8️⃣ Display the full output
    Write-Host $result
    
    # Extract and highlight final result section
    if ($result -match "(?s)=== FINAL OUTPUT ===(.*?)(?=\n\n|\Z)") {
        Write-Host "`n================= 🌟 FINAL RESULT =================" -ForegroundColor Yellow
        Write-Host $matches[1] -ForegroundColor White
        Write-Host "====================================================" -ForegroundColor Yellow
    }
} catch {
    Write-Host "❌ Error running agent: $_" -ForegroundColor Red
    Write-Host "Full output:" -ForegroundColor Yellow
    Write-Host $result
}

# 9️⃣ Optional: Launch Streamlit web interface automatically
Write-Host "`n🌐 Would you like to launch Streamlit Web UI? (Y/N)" -ForegroundColor Cyan
$response = Read-Host
if ($response -eq "Y" -or $response -eq "y") {
    Write-Host "🚀 Launching Streamlit Web UI in browser..." -ForegroundColor Green
    Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd 'C:\GEN AI INTERN'; .venv\Scripts\activate; `$env:OPENAI_API_KEY='$env:OPENAI_API_KEY'; py -m streamlit run app.py"
} else {
    Write-Host "✅ Setup complete! You can run the agent anytime with:" -ForegroundColor Green
    Write-Host "   py rag_agent.py `"Your question here`"" -ForegroundColor Yellow
    Write-Host "   OR" -ForegroundColor Yellow
    Write-Host "   py -m streamlit run app.py" -ForegroundColor Yellow
}


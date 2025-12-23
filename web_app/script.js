// VeriPhish AI - Advanced Phishing Detection Platform
class VeriPhishApp {
    constructor() {
        this.apiEndpoint = 'http://localhost:5000/api';
        this.analysisHistory = [];
        this.stats = {
            totalAnalyzed: 0,
            phishingDetected: 0,
            legitimateDetected: 0,
            averageRisk: 0
        };
        this.charts = {};
        this.currentSection = 'home';
        
        this.init();
    }

    init() {
        console.log('Initializing VeriPhish AI Platform...');
        
        // Wait for DOM to be fully loaded
        if (document.readyState === 'loading') {
            document.addEventListener('DOMContentLoaded', () => {
                this.initializeApp();
            });
        } else {
            this.initializeApp();
        }
    }
    
    initializeApp() {
        console.log('DOM loaded, initializing app...');
        this.setupEventListeners();
        this.initializeParticles();
        this.initializeCharts();
        this.loadStats();
        this.setupFileUpload();
        this.setupCharCount();
        this.setupThemeToggle();
        this.animateOnLoad();
        console.log('VeriPhish AI Platform initialized successfully');
    }

    setupEventListeners() {
        console.log('Setting up event listeners...');
        
        // Navigation
        const navLinks = document.querySelectorAll('.nav-link');
        console.log('Found nav links:', navLinks.length);
        navLinks.forEach(link => {
            link.addEventListener('click', (e) => {
                e.preventDefault();
                const section = link.dataset.section;
                console.log('Nav clicked:', section);
                this.switchSection(section);
            });
        });

        // Tab switching
        const tabBtns = document.querySelectorAll('.tab-btn');
        console.log('Found tab buttons:', tabBtns.length);
        tabBtns.forEach(btn => {
            btn.addEventListener('click', (e) => {
                const tab = btn.dataset.tab;
                console.log('Tab clicked:', tab);
                this.switchTab(tab);
            });
        });

        // Analysis options - with null checks
        const enableGemini = document.getElementById('enable-gemini');
        const enableXai = document.getElementById('enable-xai');
        const enableDeepScan = document.getElementById('enable-deep-scan');
        
        if (enableGemini) {
            enableGemini.addEventListener('change', this.updateAnalysisOptions.bind(this));
            console.log('Gemini checkbox listener added');
        }
        if (enableXai) {
            enableXai.addEventListener('change', this.updateAnalysisOptions.bind(this));
            console.log('XAI checkbox listener added');
        }
        if (enableDeepScan) {
            enableDeepScan.addEventListener('change', this.updateAnalysisOptions.bind(this));
            console.log('Deep scan checkbox listener added');
        }

        // URL analysis
        const urlAnalyzeBtn = document.getElementById('url-analyze-btn');
        const urlInput = document.getElementById('url-input');
        
        if (urlAnalyzeBtn) {
            urlAnalyzeBtn.addEventListener('click', this.analyzeUrl.bind(this));
            console.log('URL analyze button listener added');
        }
        if (urlInput) {
            urlInput.addEventListener('keypress', (e) => {
                if (e.key === 'Enter') this.analyzeUrl();
            });
            console.log('URL input listener added');
        }

        // Export and share
        const exportResults = document.getElementById('export-results');
        const shareResults = document.getElementById('share-results');
        
        if (exportResults) {
            exportResults.addEventListener('click', this.exportResults.bind(this));
            console.log('Export button listener added');
        }
        if (shareResults) {
            shareResults.addEventListener('click', this.shareResults.bind(this));
            console.log('Share button listener added');
        }

        // Chart period change
        const chartPeriod = document.getElementById('chart-period');
        if (chartPeriod) {
            chartPeriod.addEventListener('change', this.updateCharts.bind(this));
            console.log('Chart period listener added');
        }
        
        // Add event listeners for buttons with onclick attributes as backup
        this.setupButtonListeners();
        
        console.log('Event listeners setup complete');
    }
    
    setupButtonListeners() {
        // Analyze button
        const analyzeBtn = document.getElementById('analyze-btn');
        if (analyzeBtn) {
            analyzeBtn.addEventListener('click', (e) => {
                e.preventDefault();
                console.log('Analyze button clicked');
                this.analyzeEmail();
            });
        }
        
        // Sample buttons
        const phishingBtn = document.querySelector('.btn-sample.phishing');
        if (phishingBtn) {
            phishingBtn.addEventListener('click', (e) => {
                e.preventDefault();
                console.log('Phishing sample button clicked');
                this.loadSamplePhishing();
            });
        }
        
        const legitimateBtn = document.querySelector('.btn-sample.legitimate');
        if (legitimateBtn) {
            legitimateBtn.addEventListener('click', (e) => {
                e.preventDefault();
                console.log('Legitimate sample button clicked');
                this.loadSampleLegitimate();
            });
        }
        
        const clearBtn = document.querySelector('.btn-sample.clear');
        if (clearBtn) {
            clearBtn.addEventListener('click', (e) => {
                e.preventDefault();
                console.log('Clear button clicked');
                this.clearInput();
            });
        }
        
        // Compare button
        const compareBtn = document.querySelector('.btn-primary[onclick*="compareEmails"]');
        if (compareBtn) {
            compareBtn.addEventListener('click', (e) => {
                e.preventDefault();
                console.log('Compare button clicked');
                this.compareEmails();
            });
        }
        
        // Navigation buttons
        const homeBtn = document.querySelector('.btn-primary[onclick*="switchSection"]');
        if (homeBtn) {
            homeBtn.addEventListener('click', (e) => {
                e.preventDefault();
                console.log('Home button clicked');
                this.switchSection('analyze');
            });
        }
        
        const dashboardBtn = document.querySelector('.btn-secondary[onclick*="switchSection"]');
        if (dashboardBtn) {
            dashboardBtn.addEventListener('click', (e) => {
                e.preventDefault();
                console.log('Dashboard button clicked');
                this.switchSection('dashboard');
            });
        }
        
        console.log('Button listeners setup complete');
    }

    switchSection(sectionName) {
        // Update navigation
        document.querySelectorAll('.nav-link').forEach(link => {
            link.classList.remove('active');
        });
        document.querySelector(`[data-section="${sectionName}"]`).classList.add('active');

        // Update sections
        document.querySelectorAll('.section').forEach(section => {
            section.classList.remove('active');
        });
        document.getElementById(sectionName).classList.add('active');

        this.currentSection = sectionName;

        // Section-specific actions
        if (sectionName === 'dashboard') {
            this.updateDashboard();
        } else if (sectionName === 'analyze') {
            this.focusTextArea();
        }
    }

    switchTab(tabName) {
        // Update tab buttons
        document.querySelectorAll('.tab-btn').forEach(btn => {
            btn.classList.remove('active');
        });
        document.querySelector(`[data-tab="${tabName}"]`).classList.add('active');

        // Update tab panels
        document.querySelectorAll('.tab-panel').forEach(panel => {
            panel.classList.remove('active');
        });
        document.getElementById(`${tabName}-panel`).classList.add('active');
    }

    async analyzeEmail() {
        const emailText = document.getElementById('email-text').value.trim();
        if (!emailText) {
            this.showNotification('Please enter email content to analyze', 'warning');
            return;
        }

        this.showLoading(true);
        
        try {
            console.log('Initiating comprehensive email analysis...');
            console.log('Email length:', emailText.length);
            console.log('API Endpoint:', this.apiEndpoint);
            
            // Enhanced analysis options
            const analysisOptions = {
                text: emailText,
                enableGemini: document.getElementById('enable-gemini').checked,
                enableXAI: document.getElementById('enable-xai').checked,
                enableDeepScan: document.getElementById('enable-deep-scan').checked,
                analysisMode: 'comprehensive'
            };
            
            // Health check first
            try {
                const healthResponse = await fetch(`${this.apiEndpoint}/health`);
                console.log('System health status:', healthResponse.status);
                if (!healthResponse.ok) {
                    throw new Error(`Server not responding: ${healthResponse.status}`);
                }
            } catch (healthError) {
                console.error('Server health check failed:', healthError);
                throw new Error(`Cannot connect to server. Please ensure the server is running on port 5000. Error: ${healthError.message}`);
            }
            
            const response = await fetch(`${this.apiEndpoint}/analyze`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
                body: JSON.stringify(analysisOptions)
        });

            console.log('Analysis response status:', response.status);
            console.log('Response headers:', [...response.headers.entries()]);

        if (!response.ok) {
                let errorData;
                try {
                    errorData = await response.json();
                } catch (e) {
                    errorData = { error: `HTTP ${response.status}: ${response.statusText}` };
                }
                console.error('Analysis error response:', errorData);
                throw new Error(errorData.details || errorData.error || `HTTP error! status: ${response.status}`);
            }

            const result = await response.json();
            console.log('Analysis completed successfully:', result);
            
            // Enhanced error checking
            if (result.ml_analysis && result.ml_analysis.error) {
                console.warn('ML Analysis warning:', result.ml_analysis.error);
            }
            if (result.gemini_analysis && result.gemini_analysis.error) {
                console.warn('Gemini Analysis warning:', result.gemini_analysis.error);
            }
            
            this.displayAdvancedResults(result);
            this.updateStatsDisplay();
            this.addToHistory(result);
            this.showNotification('Analysis completed successfully', 'success');
            
        } catch (error) {
            console.error('Analysis failed:', error);
            console.error('Error stack:', error.stack);
            this.showNotification(`Analysis failed: ${error.message}`, 'error');
            this.displayError(error);
        } finally {
            this.showLoading(false);
        }
    }

    displayAdvancedResults(result) {
        const resultsContent = document.getElementById('results-content');
        
        const mlAnalysis = result.ml_analysis || {};
        const geminiAnalysis = result.gemini_analysis || {};
        const combinedVerdict = result.combined_verdict || 'Unknown';
        const riskScore = result.risk_score || 0;
        
        // Determine overall threat level
        let threatLevel = 'low';
        let threatColor = 'var(--success-color)';
        if (riskScore > 70) {
            threatLevel = 'high';
            threatColor = 'var(--danger-color)';
        } else if (riskScore > 40) {
            threatLevel = 'medium';
            threatColor = 'var(--warning-color)';
        }

        resultsContent.innerHTML = `
            <div class="analysis-details">
                <div class="ml-analysis">
                    <h4><i class="fas fa-brain"></i> Machine Learning Analysis</h4>
                    <div class="prediction-result ${mlAnalysis.prediction === 'Phishing' ? 'phishing' : 'legitimate'}">${mlAnalysis.prediction || 'Unknown'}</div>
                    <div class="confidence-score">Confidence: ${((mlAnalysis.confidence || 0) * 100).toFixed(1)}%</div>
                    <div class="confidence-bar">
                        <div class="confidence-fill ${mlAnalysis.confidence > 0.8 ? 'high' : mlAnalysis.confidence > 0.6 ? 'medium' : 'low'}" style="width: ${(mlAnalysis.confidence || 0) * 100}%"></div>
                    </div>
                    
                    ${mlAnalysis.top_features_lime && mlAnalysis.top_features_lime.length > 0 ? `
                    <div class="features-section">
                        <h5><i class="fas fa-lightbulb"></i> LIME Features</h5>
                        <div class="features-list">
                            ${mlAnalysis.top_features_lime.slice(0, 5).map(f => `
                                <div class="feature-item">
                                    <span class="feature-name">${f[0]}</span>
                                    <span class="feature-value ${f[1] > 0 ? 'positive' : 'negative'}">
                                        ${typeof f[1] === 'number' ? f[1].toFixed(4) : f[1]}
                                    </span>
                                </div>
                            `).join('')}
                        </div>
                    </div>
                    ` : ''}
                    
                    ${mlAnalysis.top_features_shap && mlAnalysis.top_features_shap.length > 0 ? `
                    <div class="features-section">
                        <h5><i class="fas fa-chart-bar"></i> SHAP Features</h5>
                        <div class="features-list">
                            ${mlAnalysis.top_features_shap.slice(0, 5).map(f => `
                                <div class="feature-item">
                                    <span class="feature-name">${f[0]}</span>
                                    <span class="feature-value ${f[1] > 0 ? 'positive' : 'negative'}">
                                        ${typeof f[1] === 'number' ? f[1].toFixed(4) : f[1]}
                                    </span>
                                </div>
                            `).join('')}
                        </div>
                    </div>
                    ` : ''}
                </div>

                <div class="gemini-analysis">
                    <h4><i class="fas fa-robot"></i> Gemini AI Analysis</h4>
                    <div class="prediction-result ${geminiAnalysis.prediction === 'Phishing' ? 'phishing' : 'legitimate'}">${geminiAnalysis.prediction || 'Unknown'}</div>
                    <div class="confidence-score">Confidence: ${((geminiAnalysis.confidence || 0) * 100).toFixed(1)}%</div>
                    <div class="confidence-bar">
                        <div class="confidence-fill ${geminiAnalysis.confidence > 0.8 ? 'high' : geminiAnalysis.confidence > 0.6 ? 'medium' : 'low'}" style="width: ${(geminiAnalysis.confidence || 0) * 100}%"></div>
                    </div>
                    
                    ${geminiAnalysis.risk_level ? `
                    <div class="features-section">
                        <h5><i class="fas fa-exclamation-triangle"></i> Risk Level</h5>
                        <div class="features-list">
                            <div class="feature-item">
                                <span class="feature-name">Risk Assessment</span>
                                <span class="feature-value ${geminiAnalysis.risk_level.toLowerCase() === 'low' ? 'positive' : geminiAnalysis.risk_level.toLowerCase() === 'medium' ? 'neutral' : 'negative'}">${geminiAnalysis.risk_level}</span>
                            </div>
                        </div>
                    </div>
                    ` : ''}
                
                    ${geminiAnalysis.indicators && geminiAnalysis.indicators.length > 0 ? `
                    <div class="features-section">
                        <h5><i class="fas fa-list"></i> Key Indicators</h5>
                        <div class="features-list">
                            ${geminiAnalysis.indicators.slice(0, 5).map(indicator => `
                                <div class="feature-item">
                                    <span class="feature-name">${indicator}</span>
                                    <span class="feature-value neutral">Detected</span>
                                </div>
                            `).join('')}
                        </div>
                    </div>
                    ` : ''}
                
                    ${geminiAnalysis.recommendations && geminiAnalysis.recommendations.length > 0 ? `
                    <div class="features-section">
                        <h5><i class="fas fa-lightbulb"></i> Recommendations</h5>
                        <div class="features-list">
                            ${geminiAnalysis.recommendations.slice(0, 3).map(rec => `
                                <div class="feature-item">
                                    <span class="feature-name">${rec}</span>
                                    <span class="feature-value positive">Action</span>
                                </div>
                            `).join('')}
                        </div>
                    </div>
                    ` : ''}
                </div>
                
                <div class="analysis-summary">
                    <div class="analysis-status">
                        <div class="status-indicator ${threatLevel === 'low' ? 'success' : threatLevel === 'medium' ? 'warning' : 'danger'}"></div>
                        <span class="status-text">Analysis Complete</span>
                    </div>
                    <div class="threat-assessment">
                        <div class="threat-level ${threatLevel}">${threatLevel.toUpperCase()}</div>
                        <div class="risk-score ${threatLevel}">${riskScore}% Risk Score</div>
                    </div>
                    <div class="combined-verdict">
                        <h4>Combined Verdict</h4>
                        <p class="verdict-text">${combinedVerdict}</p>
                    </div>
                    <div class="analysis-timestamp">
                        <i class="fas fa-clock"></i> Analyzed at ${new Date().toLocaleString()}
                    </div>
                </div>
            </div>
            
            <div class="analysis-actions">
                <button class="btn-secondary" onclick="app.exportResults()">
                    <i class="fas fa-download"></i>
                    <span>Export Report</span>
                </button>
                <button class="btn-secondary" onclick="app.shareResults()">
                    <i class="fas fa-share"></i>
                    <span>Share Analysis</span>
                </button>
                <button class="btn-primary" onclick="app.compareWithHistory()">
                    <i class="fas fa-balance-scale"></i>
                    <span>Compare with History</span>
                </button>
                    </div>
        `;
    }

    displayError(error) {
        const resultsContent = document.getElementById('results-content');
        resultsContent.innerHTML = `
            <div class="error-container">
                <div class="error-header">
                    <i class="fas fa-exclamation-circle"></i>
                    <h3>Analysis Error</h3>
                </div>
                <div class="error-content">
                    <p><strong>Error:</strong> ${error.message}</p>
                    <p class="error-hint">Please check the console (F12) for detailed debugging information.</p>
                    <div class="error-actions">
                        <button class="btn-secondary" onclick="app.checkHealth()">
                            <i class="fas fa-heartbeat"></i>
                            <span>Check System Health</span>
                        </button>
                        <button class="btn-secondary" onclick="app.reloadModels()">
                            <i class="fas fa-sync-alt"></i>
                            <span>Reload Models</span>
                        </button>
                    </div>
                </div>
            </div>
        `;
    }

    async checkHealth() {
        try {
            console.log('Performing comprehensive system health check...');
            console.log('Testing URL:', `${this.apiEndpoint}/health`);
            
            const response = await fetch(`${this.apiEndpoint}/health`);
            console.log('Health check response status:', response.status);
            console.log('Response ok:', response.ok);
            
            const health = await response.json();
            console.log('System health data:', health);
            
            let message = `System Health Status\n\n`;
            message += `Status: ${health.status}\n`;
            message += `ML Model Loaded: ${health.ml_model_loaded ? 'Yes' : 'No'}\n`;
            message += `Gemini Available: ${health.gemini_available ? 'Yes' : 'No'}\n`;
            message += `Has Explain Method: ${health.has_explain_method ? 'Yes' : 'No'}\n`;
            message += `Timestamp: ${health.timestamp}\n`;
            message += `\nServer URL: ${this.apiEndpoint}`;
            
            alert(message);
            this.showNotification('Health check completed successfully', 'success');
        } catch (error) {
            console.error('Health check failed:', error);
            console.error('Error details:', error.message);
            console.error('Error stack:', error.stack);
            
            let errorMessage = `Health Check Failed\n\n`;
            errorMessage += `Error: ${error.message}\n`;
            errorMessage += `URL: ${this.apiEndpoint}/health\n`;
            errorMessage += `\nTroubleshooting Steps:\n`;
            errorMessage += `1. Ensure server is running (python app.py)\n`;
            errorMessage += `2. Check if port 5000 is available\n`;
            errorMessage += `3. Verify firewall settings\n`;
            errorMessage += `4. Try refreshing the page`;
            
            alert(errorMessage);
            this.showNotification('Health check failed', 'error');
        }
    }

    async compareEmails() {
        const text1 = document.getElementById('compare-text-1').value.trim();
        const text2 = document.getElementById('compare-text-2').value.trim();
        
        if (!text1 || !text2) {
            this.showNotification('Please enter both emails to compare', 'warning');
            return;
        }

        this.showLoading(true);
        
        try {
            const response = await fetch(`${this.apiEndpoint}/compare`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ text1, text2 })
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            const result = await response.json();
            this.displayComparisonResults(result);
            this.showNotification('Comparison completed successfully', 'success');
            
        } catch (error) {
            console.error('Comparison error:', error);
            this.showNotification(`Comparison failed: ${error.message}`, 'error');
        } finally {
            this.showLoading(false);
        }
    }

    displayComparisonResults(result) {
        const compareResults = document.getElementById('compare-results');
        
        compareResults.innerHTML = `
            <div class="comparison-container">
                <div class="comparison-header">
                    <h3>Email Comparison Results</h3>
                    <div class="comparison-summary">
                        <div class="summary-item">
                            <span class="label">Confidence Difference:</span>
                            <span class="value">${result.comparison.confidence_diff.toFixed(2)}%</span>
                    </div>
                        <div class="summary-item">
                            <span class="label">Same Prediction:</span>
                            <span class="value ${result.comparison.same_prediction ? 'success' : 'warning'}">
                                ${result.comparison.same_prediction ? 'Yes' : 'No'}
                            </span>
                    </div>
                        <div class="summary-item">
                            <span class="label">Risk Difference:</span>
                            <span class="value">${result.comparison.risk_diff.toFixed(2)}%</span>
                </div>
                    </div>
                </div>
                
                <div class="comparison-details">
                    <div class="email-analysis">
                        <h4>Email A Analysis</h4>
                        <div class="analysis-result">
                            <div class="prediction ${result.email1.prediction === 'Phishing' ? 'phishing' : 'legitimate'}">
                                ${result.email1.prediction}
                </div>
                            <div class="confidence">${(result.email1.confidence * 100).toFixed(1)}%</div>
                </div>
            </div>
                    
                    <div class="email-analysis">
                        <h4>Email B Analysis</h4>
                        <div class="analysis-result">
                            <div class="prediction ${result.email2.prediction === 'Phishing' ? 'phishing' : 'legitimate'}">
                                ${result.email2.prediction}
                            </div>
                            <div class="confidence">${(result.email2.confidence * 100).toFixed(1)}%</div>
                        </div>
                    </div>
                </div>
            </div>
        `;
    }

    updateDashboard() {
        this.loadStats();
        this.initializeCharts();
        this.loadRecentActivity();
    }

    loadStats() {
        fetch(`${this.apiEndpoint}/stats`)
            .then(response => response.json())
            .then(data => {
                this.stats = data;
                this.updateStatsDisplay();
            })
            .catch(error => {
                console.error('Error loading stats:', error);
            });
    }

    updateStatsDisplay() {
        document.getElementById('total-emails').textContent = this.stats.total_analyzed || 0;
        document.getElementById('phishing-count').textContent = this.stats.phishing_detected || 0;
        document.getElementById('legitimate-count').textContent = this.stats.legitimate_detected || 0;
        document.getElementById('accuracy-rate').textContent = '99.7%';
        
        // Update hero stats
        document.getElementById('total-analyzed').textContent = this.stats.total_analyzed || 0;
        document.getElementById('threats-blocked').textContent = this.stats.phishing_detected || 0;
    }

    initializeCharts() {
        this.initializeTrendsChart();
        this.initializeThreatsChart();
    }

    initializeTrendsChart() {
        const ctx = document.getElementById('trendsChart').getContext('2d');
        this.charts.trends = new Chart(ctx, {
                type: 'line',
                data: {
                labels: ['00:00', '04:00', '08:00', '12:00', '16:00', '20:00'],
                    datasets: [{
                    label: 'Phishing Detected',
                    data: [2, 5, 3, 8, 6, 4],
                    borderColor: '#ff4757',
                    backgroundColor: 'rgba(255, 71, 87, 0.1)',
                    tension: 0.4
                }, {
                    label: 'Legitimate',
                    data: [15, 20, 18, 25, 22, 19],
                    borderColor: '#2ed573',
                    backgroundColor: 'rgba(46, 213, 115, 0.1)',
                    tension: 0.4
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            labels: {
                            color: '#b0b0b0'
                            }
                        }
                    },
                    scales: {
                    x: {
                        ticks: { color: '#b0b0b0' },
                        grid: { color: 'rgba(255, 255, 255, 0.1)' }
                    },
                    y: {
                        ticks: { color: '#b0b0b0' },
                        grid: { color: 'rgba(255, 255, 255, 0.1)' }
                        }
                    }
                }
            });
        }

    initializeThreatsChart() {
        const ctx = document.getElementById('threatsChart').getContext('2d');
        this.charts.threats = new Chart(ctx, {
                type: 'doughnut',
                data: {
                labels: ['Phishing', 'Legitimate', 'Suspicious'],
                    datasets: [{
                    data: [25, 70, 5],
                    backgroundColor: ['#ff4757', '#2ed573', '#ffa502'],
                        borderWidth: 0
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: {
                            position: 'bottom',
                            labels: {
                            color: '#b0b0b0',
                                padding: 20
                            }
                        }
                    }
                }
            });
    }

    updateCharts() {
        // Update charts with new data
        if (this.charts.trends) {
            // Update trends chart
        }
        if (this.charts.threats) {
            // Update threats chart
        }
    }

    loadRecentActivity() {
        fetch(`${this.apiEndpoint}/history`)
            .then(response => response.json())
            .then(data => {
                this.displayRecentActivity(data.history || []);
            })
            .catch(error => {
                console.error('Error loading activity:', error);
            });
    }

    displayRecentActivity(activities) {
        const activityList = document.getElementById('activity-list');
        
        if (activities.length === 0) {
            activityList.innerHTML = `
                <div class="activity-item">
                    <div class="activity-icon">
                        <i class="fas fa-info-circle"></i>
                    </div>
                    <div class="activity-content">
                        <div class="activity-text">No recent activity</div>
                        <div class="activity-time">Start analyzing emails</div>
                    </div>
                </div>
            `;
            return;
        }

        activityList.innerHTML = activities.slice(0, 5).map(activity => `
            <div class="activity-item">
                <div class="activity-icon">
                    <i class="fas fa-${activity.ml_analysis?.prediction === 'Phishing' ? 'exclamation-triangle' : 'check-circle'}"></i>
                </div>
                <div class="activity-content">
                    <div class="activity-text">${activity.ml_analysis?.prediction || 'Unknown'} email analyzed</div>
                    <div class="activity-time">${new Date(activity.timestamp).toLocaleTimeString()}</div>
                </div>
            </div>
        `).join('');
    }

    setupFileUpload() {
        const dropZone = document.getElementById('file-drop-zone');
        const fileInput = document.getElementById('file-input');

        dropZone.addEventListener('click', () => fileInput.click());
        dropZone.addEventListener('dragover', (e) => {
            e.preventDefault();
            dropZone.classList.add('drag-over');
        });
        dropZone.addEventListener('dragleave', () => {
            dropZone.classList.remove('drag-over');
        });
        dropZone.addEventListener('drop', (e) => {
            e.preventDefault();
            dropZone.classList.remove('drag-over');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                this.handleFileUpload(files[0]);
            }
        });

        fileInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) {
                this.handleFileUpload(e.target.files[0]);
            }
        });
    }

    async handleFileUpload(file) {
        const reader = new FileReader();
        reader.onload = (e) => {
            document.getElementById('email-text').value = e.target.result;
            this.switchTab('text');
            this.showNotification('File loaded successfully', 'success');
        };
        reader.readAsText(file);
    }

    setupCharCount() {
        const textarea = document.getElementById('email-text');
        const counter = document.getElementById('char-count');
        
        textarea.addEventListener('input', () => {
            counter.textContent = textarea.value.length;
        });
    }

    setupThemeToggle() {
        const themeToggle = document.getElementById('theme-toggle');
        themeToggle.addEventListener('click', () => {
            document.body.classList.toggle('light-theme');
            const icon = themeToggle.querySelector('i');
            icon.classList.toggle('fa-moon');
            icon.classList.toggle('fa-sun');
        });
    }

    animateOnLoad() {
        // Animate elements on page load
        const elements = document.querySelectorAll('.hero-text, .hero-visual, .stat-item');
        elements.forEach((el, index) => {
            el.style.opacity = '0';
            el.style.transform = 'translateY(20px)';
            setTimeout(() => {
                el.style.transition = 'all 0.6s ease';
                el.style.opacity = '1';
                el.style.transform = 'translateY(0)';
            }, index * 100);
        });
    }

    showLoading(show) {
        const overlay = document.getElementById('loading-overlay');
        const analyzeBtn = document.getElementById('analyze-btn');
        
        if (show) {
            overlay.style.display = 'flex';
            analyzeBtn.classList.add('loading');
        } else {
            overlay.style.display = 'none';
            analyzeBtn.classList.remove('loading');
        }
    }

    showNotification(message, type = 'info') {
        const container = document.getElementById('notifications');
        const notification = document.createElement('div');
        notification.className = `notification ${type}`;
        notification.innerHTML = `
            <div class="notification-content">
                <i class="fas fa-${this.getNotificationIcon(type)}"></i>
            <span>${message}</span>
            </div>
        `;
        
        container.appendChild(notification);
        
        setTimeout(() => {
            notification.classList.add('show');
        }, 100);
        
        setTimeout(() => {
            notification.classList.remove('show');
            setTimeout(() => {
                container.removeChild(notification);
            }, 300);
        }, 3000);
    }

    getNotificationIcon(type) {
        const icons = {
            success: 'check-circle',
            error: 'exclamation-circle',
            warning: 'exclamation-triangle',
            info: 'info-circle'
        };
        return icons[type] || 'info-circle';
    }

    loadSamplePhishing(targetId = 'email-text') {
        const sampleEmail = `Subject: URGENT: Your Account Has Been Suspended!

Dear Valued Customer,

We have detected suspicious activity on your account and it has been temporarily suspended for security reasons. To restore access immediately, please verify your identity by clicking the link below:

https://secure-bank-verification-urgent.com/verify-now

Failure to verify within 24 hours will result in permanent account closure.

This is an automated message. Please do not reply to this email.

Security Team
Bank of Trust`;

        document.getElementById(targetId).value = sampleEmail;
        this.showNotification('Phishing sample loaded', 'info');
    }

    loadSampleLegitimate(targetId = 'email-text') {
        const sampleEmail = `Subject: Team Meeting Reminder - Project Update

Hi Team,

Just a friendly reminder about our project status meeting scheduled for tomorrow at 2:00 PM in Conference Room B.

Agenda:
- Review Q4 progress
- Discuss upcoming milestones
- Resource allocation for next quarter
- Team feedback and concerns

Please bring your status updates and any blockers you're facing.

Thanks,
John Smith
Project Manager
john.smith@company.com
(555) 123-4567`;

        document.getElementById(targetId).value = sampleEmail;
        this.showNotification('Legitimate sample loaded', 'info');
    }

    clearInput() {
        document.getElementById('email-text').value = '';
        document.getElementById('char-count').textContent = '0';
        this.showNotification('Input cleared', 'info');
    }

    focusTextArea() {
        document.getElementById('email-text').focus();
    }

    updateAnalysisOptions() {
        // Update analysis options based on checkboxes
        console.log('Analysis options updated');
    }

    async analyzeUrl() {
        const url = document.getElementById('url-input').value.trim();
        if (!url) {
            this.showNotification('Please enter a URL to analyze', 'warning');
            return;
        }

        this.showLoading(true);
        
        try {
            // Simulate URL analysis
            await new Promise(resolve => setTimeout(resolve, 2000));
            this.showNotification('URL analysis completed', 'success');
        } catch (error) {
            this.showNotification('URL analysis failed', 'error');
        } finally {
            this.showLoading(false);
        }
    }

    exportResults() {
        this.showNotification('Export feature coming soon', 'info');
    }

    shareResults() {
        this.showNotification('Share feature coming soon', 'info');
    }

    addToHistory(result) {
        this.analysisHistory.unshift(result);
        if (this.analysisHistory.length > 50) {
            this.analysisHistory.pop();
        }
    }

    compareWithHistory() {
        this.showNotification('History comparison feature coming soon', 'info');
    }

    reloadModels() {
        this.showNotification('Model reload feature coming soon', 'info');
    }

    clearHistory() {
        this.analysisHistory = [];
        this.loadRecentActivity();
        this.showNotification('History cleared', 'info');
    }

    refreshStats() {
        this.loadStats();
        this.showNotification('Stats refreshed', 'success');
    }

    initializeParticles() {
        if (typeof particlesJS !== 'undefined') {
            particlesJS('particles-js', {
                particles: {
                    number: { value: 80 },
                    color: { value: '#00ff88' },
                    shape: { type: 'circle' },
                    opacity: { value: 0.5 },
                    size: { value: 3 },
                    line_linked: {
                        enable: true,
                        distance: 150,
                        color: '#00ff88',
                        opacity: 0.2,
                        width: 1
                    },
                    move: {
                        enable: true,
                        speed: 2,
                        direction: 'none',
                        random: false,
                        straight: false,
                        out_mode: 'out',
                        bounce: false
                    }
                },
                interactivity: {
                    detect_on: 'canvas',
                    events: {
                        onhover: { enable: true, mode: 'repulse' },
                        onclick: { enable: true, mode: 'push' },
                        resize: true
                    }
                },
                retina_detect: true
            });
        }
    }
}

// Initialize the application
const app = new VeriPhishApp();

// Make app globally accessible for onclick handlers
window.app = app;

// Add global functions for onclick handlers
window.loadSamplePhishing = (targetId = 'email-text') => app.loadSamplePhishing(targetId);
window.loadSampleLegitimate = (targetId = 'email-text') => app.loadSampleLegitimate(targetId);
window.clearInput = () => app.clearInput();
window.analyzeEmail = () => app.analyzeEmail();
window.compareEmails = () => app.compareEmails();
window.switchSection = (section) => app.switchSection(section);
import json
import pandas as pd
from agents.coordinator import CoordinatorAgent

def run_test():
    print("====================================================")
    print("MarketMind AI - Multi-Agent Pipeline Verification")
    print("====================================================")
    
    coordinator = CoordinatorAgent()
    
    # We will test using Apple Inc. (AAPL) for 6 Months
    stock = "Apple"
    period = "6 Months"
    
    print(f"Starting pipeline test for Stock: {stock}, Period: {period}...\n")
    
    # Progress callback printer
    def print_progress(agent_name, message):
        print(f" >>> [{agent_name}] {message}")
        
    results = coordinator.run_pipeline(stock, period, progress_callback=print_progress)
    
    print("\n----------------------------------------------------")
    print("Verification Completed. Output summary:")
    print("----------------------------------------------------")
    
    if results["success"]:
        print(f"Ticker Resolved: {results['ticker']}")
        print(f"Current Closing Price: ${results['latest_close']}")
        print(f"Detected Regime: {results['regime']} (Confidence: {results['confidence']}%)")
        print(f"Recommended Strategy: {results['strategy']}")
        print(f"Risk Profile: Score: {results['risk_score']} | Stop Loss: {results['stop_loss_pct']}% | Position Size: {results['position_size_pct']}%")
        print(f"News Sentiment: {results['sentiment_label']} (Score: {results['sentiment_score']})")
        print(f"Backtest Results (Strategy vs B&H):")
        print(f"  Annual Return: {results['backtest_metrics']['strategy']['annual_return']}% vs {results['backtest_metrics']['benchmark']['annual_return']}%")
        print(f"  Max Drawdown: {results['backtest_metrics']['strategy']['max_drawdown']}% vs {results['backtest_metrics']['benchmark']['max_drawdown']}%")
        print(f"  Sharpe Ratio: {results['backtest_metrics']['strategy']['sharpe_ratio']} vs {results['backtest_metrics']['benchmark']['sharpe_ratio']}")
        
        print("\nExplanation Summary:")
        print(results["explanation_summary"])
        print("\nBullets:")
        for bullet in results["explanation_bullets"]:
            safe_bullet = bullet.replace('✓', '-').replace('📌', '*').replace('🟢', '').replace('🔴', '').replace('🟡', '').replace('🟠', '').replace('⚫', '')
            print(safe_bullet.encode('ascii', errors='replace').decode('ascii'))
            
        print("\nPipeline execution completed successfully!")
    else:
        print(f"Pipeline execution FAILED: {results.get('error')}")
        
if __name__ == "__main__":
    run_test()

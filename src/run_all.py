"""Run both analyses in order.

Usage (from the repo root):  python src/run_all.py
(Data is already in data/raw/; run src/fetch_data.py first only to refresh it.)
"""
import analysis_growth
import analysis_gradient

if __name__ == "__main__":
    print("== Analysis 1: growth of AI training compute ==")
    analysis_growth.main()
    print("\n== Analysis 2: gradient descent as a dynamical system ==")
    analysis_gradient.main()

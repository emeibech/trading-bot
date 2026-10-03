import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "trading_algo.main:app",
        host="127.0.0.1",
        port=8080,
        workers=1,
        env_file=".env",
    )

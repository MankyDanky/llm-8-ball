# 8 Ball Against an LLM

Play eight ball against a Qwen model trained on Trajectory. The [Next.js game](web/frontend/) stores each player's game in the browser. The [Python API](web/backend/) runs the same Pooltool physics used in training and calls the deployed model for bot turns. Training code and results are in [trajectory/](trajectory/).
<img width="2664" height="1732" alt="image" src="https://github.com/user-attachments/assets/4fef2c83-00f9-4449-8279-b0aadc61fc36" />

## Run locally

In one terminal:

```sh
cd web/backend
uv run --group dev uvicorn main:app --host 127.0.0.1 --port 8018
```

In another:

```sh
cd web/frontend
npm ci
npm run dev
```

Open `http://localhost:3000`. Set `TRAJECTORY_API_KEY` in the backend's environment to enable bot turns. See [web/backend/.env.example](web/backend/.env.example) for other settings.

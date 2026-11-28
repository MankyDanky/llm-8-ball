# 8 Ball Against an LLM

Play eight ball against a Qwen model trained on Trajectory. The [Next.js game](web/frontend/) stores each player's game in the browser. The [Python API](web/backend/) runs the same Pooltool physics used in training and calls the deployed model for bot turns. Training code and results are in [trajectory/](trajectory/).

## Run locally

In one terminal:

```sh
cd web/backend
uv run --group dev uvicorn main:app --host 127.0.0.1 --port 8018
```

In another:

```sh
cd web/frontend
pnpm install
pnpm dev
```

Open `http://localhost:3000`. Set `TRAJECTORY_API_KEY` in the backend's environment to enable bot turns. See [web/backend/.env.example](web/backend/.env.example) for other settings.

## Deploy

Import the repository root into Vercel and select **Services** as its framework preset. [vercel.json](vercel.json) routes the Next.js frontend and Python API. Add `TRAJECTORY_API_KEY`, a random `POOL_SESSION_SECRET` of at least 32 characters, and `GAME_ACCESS_CODE` as secret environment variables. Set `ENABLE_EXPERIMENTAL_COREPACK=1` for the pinned pnpm version. Keep the access code private: each bot turn uses paid Trajectory inference. The Python backend needs Vercel's Large Functions beta, which new projects are enrolled in automatically. Hosting can fit within Hobby limits; Trajectory inference still consumes credits.

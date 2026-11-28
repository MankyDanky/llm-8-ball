/** @type {import('next').NextConfig} */
const config = {
  agentRules: false,
  async rewrites() {
    if (process.env.NODE_ENV !== 'development') return [];
    const origin = process.env.POOL_API_ORIGIN || 'http://127.0.0.1:8018';
    return [{ source: '/api/:path*', destination: `${origin}/api/:path*` }];
  },
};

export default config;

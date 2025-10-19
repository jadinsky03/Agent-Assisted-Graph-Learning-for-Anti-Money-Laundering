import Fastify from 'fastify';
const app = Fastify();
app.get('/health', async () => ({ status: 'ok', service: 'web' }));
app.listen({ port: 3004, host: '0.0.0.0' });

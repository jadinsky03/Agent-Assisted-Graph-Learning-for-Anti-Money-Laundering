import Fastify from 'fastify';
const app = Fastify();
app.get('/health', async () => ({ status: 'ok', service: 'judge' }));
app.listen({ port: 3002, host: '0.0.0.0' });

import Fastify from 'fastify';
const app = Fastify();
app.get('/health', async () => ({ status: 'ok', service: 'narrative' }));
app.listen({ port: 3003, host: '0.0.0.0' });

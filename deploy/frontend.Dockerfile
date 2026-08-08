FROM node:22-alpine AS builder

WORKDIR /app
RUN npm config set registry https://registry.npmmirror.com \
    && npm install --global pnpm \
    && pnpm config set registry https://registry.npmmirror.com
COPY frontend/package.json frontend/pnpm-lock.yaml ./
RUN pnpm install --frozen-lockfile
COPY frontend/ ./
RUN pnpm build

FROM nginx:1.27-alpine
COPY --from=builder /app/dist /usr/share/nginx/html
COPY deploy/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 80

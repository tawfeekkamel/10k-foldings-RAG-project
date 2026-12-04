# Stage 1: Compile TypeScript + React bundle with Node
FROM node:22-alpine AS builder

WORKDIR /app

# Copy lockfile + package.json first for Docker layer caching
COPY package*.json ./
RUN npm ci --no-audit --no-fund

# Copy source and bake the API base URL into the Vite bundle at build time
COPY . .
ARG VITE_API_BASE_URL=http://localhost:8000
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL

RUN npm run build

# Stage 2: Serve only the compiled static files with lightweight Nginx (~25MB total)
FROM nginx:alpine

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /app/dist /usr/share/nginx/html

EXPOSE 80

CMD ["nginx", "-g", "daemon off;"]

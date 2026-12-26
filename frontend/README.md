# Website

Next.js, TypeScript and Tailwind CSS. The pages are in `src/app/`, shared parts in `src/components/` and the API client in `src/lib/api.ts`.

```bash
npm install
npm run dev     # http://localhost:3000
npm test
npm run lint
npm run build
```

`NEXT_PUBLIC_API_URL` sets the address of the API gateway (default `http://localhost:8000/api`). How to start the services is described in the [main README](../README.md).

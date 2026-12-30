// Only requests without a matching file get here. The rules in public/_headers would
// let browsers keep a 404 for a year, and a new file can be missing for a few seconds
// after a deploy.
export default {
  fetch: () =>
    new Response("Not found", {
      status: 404,
      headers: { "content-type": "text/plain", "cache-control": "no-store" },
    }),
};

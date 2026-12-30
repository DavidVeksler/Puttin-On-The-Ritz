import { chromium } from 'playwright';
export const launchBrowser = options => chromium.launch({ ...options, channel: process.env.PLAYWRIGHT_CHANNEL });

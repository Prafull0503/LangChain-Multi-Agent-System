from src.tools.tools import web_search, scrape_url

# output = web_search("Latest news on SL vs IND 2nd t20 match")
results = scrape_url("https://myfinal11.in/sl-vs-ind-2nd-t20i-team-india-beat-sri-lanka-by-7-wickets-also-win-the-series-under-surya")
print(results)  